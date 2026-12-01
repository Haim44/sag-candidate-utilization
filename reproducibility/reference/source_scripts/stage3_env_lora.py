"""Run the isolated, pinned CUDA BGE backfill and approved LoRA job plan."""
import argparse
import gc
from pathlib import Path
import random

from stage3_cloud_contract import BGE,BGE_SHA,SEEDS,fold_average,lines,load,split_oof,write_json,write_lines


def key(row):
    return tuple(row[k] for k in ("dataset","question_id","doc_id"))


def batches(items,batch_size):
    for i in range(0,len(items),batch_size):
        yield items[i:i+batch_size]


def tokens(tokenizer,batch):
    return tokenizer([(r["question"],r["passage"]) for r in batch],padding=True,
                     max_length=512,truncation=True,return_tensors="pt").to("cuda")


def scores(model,tokenizer,rows,batch_size,mixed_precision=True):
    import torch
    result={}
    model.eval()
    with torch.inference_mode(),torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=mixed_precision):
        for batch in batches(rows,batch_size):
            z=model(**tokens(tokenizer,batch)).logits.float().flatten().tolist()
            for row,score in zip(batch,z,strict=True):
                assert key(row) not in result
                result[key(row)]=score
    return result


def save_scores(path,result):
    write_lines(path,[dict(dataset=k[0],question_id=k[1],doc_id=k[2],score=v) for k,v in result.items()])


def fit(base,tokenizer,rows,valid,config,seed):
    import torch
    from peft import LoraConfig,TaskType,get_peft_model
    rank=config["rank"]
    assert rank in (8,16) and rows and valid
    torch.manual_seed(seed)
    model=get_peft_model(base(),LoraConfig(task_type=TaskType.SEQ_CLS,r=rank,lora_alpha=2*rank,
        lora_dropout=config["dropout"],target_modules=["query","value"],bias="none"))
    trainable={name:p for name,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(trainable.values(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    rng=random.Random(seed)
    best,state,selected_epoch,misses=float("inf"),{},0,0
    for epoch in range(1,config["epochs"]+1):
        model.train()
        shuffled=list(rows)
        rng.shuffle(shuffled)
        for batch in batches(shuffled,config["batch_size"]):
            label=torch.tensor([r["label"] for r in batch],device="cuda",dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                logits=model(**tokens(tokenizer,batch)).logits.flatten().float()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,label)
            loss.backward()
            optimizer.step()
        pred=scores(model,tokenizer,valid,config["batch_size"])
        z=torch.tensor([pred[key(r)] for r in valid],dtype=torch.float32)
        y=torch.tensor([r["label"] for r in valid],dtype=torch.float32)
        loss=float(torch.nn.functional.binary_cross_entropy_with_logits(z,y))
        if loss<best:
            best,selected_epoch,misses=loss,epoch,0
            state={n:p.detach().cpu().clone() for n,p in trainable.items()}
        else:
            misses+=1
            if misses>=config["patience"]:
                break
    assert state
    with torch.no_grad():
        for n,p in trainable.items():
            p.copy_(state[n])
    return model,dict(validation_bce=best,selected_epoch=selected_epoch,epochs_attempted=epoch)


def main(args):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    assert torch.cuda.is_available()
    tokenizer=AutoTokenizer.from_pretrained(BGE,revision=BGE_SHA)
    def base():
        return AutoModelForSequenceClassification.from_pretrained(BGE,revision=BGE_SHA).to("cuda")
    root,out=args.input,args.output
    split=load(root/"clean_split_manifest.json")
    if args.mode=="frozen":
        rows=lines(root/"missing_bge_pairs.jsonl")
        assert len(rows)==split["stage3_missing_frozen_bge_candidate_pairs"]
        for row in rows:
            assert row["split"] in ("train","validation")
            assert row["question_id"] in split["splits"][row["dataset"]][row["split"]]
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        rows.sort(key=lambda r:len(r["question"])+len(r["passage"]))
        save_scores(out/"frozen_bge_backfill.jsonl",scores(base().float(),tokenizer,rows,4,mixed_precision=False))
        return
    plan=load(root/"lora_plan.json")
    assert set(plan["datasets"])==set(split["splits"]) and tuple(plan["seeds"])==SEEDS
    for dataset,entry in plan["datasets"].items():
        path=out/dataset
        fixed=split["splits"][dataset]
        train_ids,val_ids,test_ids=(set(fixed[name]) for name in ("train","validation","test"))
        assert train_ids.isdisjoint(val_ids|test_ids)
        train=lines(root/entry["train_pairs"])
        valid=lines(root/entry["validation_pairs"])
        inventory=lines(root/entry["all_candidate_pairs"])
        assert all(r["dataset"]==dataset for r in train+valid+inventory)
        assert {r["question_id"] for r in train}<=train_ids
        assert {r["question_id"] for r in valid}<=val_ids
        validation=[r for r in inventory if r["question_id"] in val_ids]
        test=[r for r in inventory if r["question_id"] in test_ids]
        for seed in SEEDS:
            model,stats=fit(base,tokenizer,train,valid,entry["main_config"],seed)
            model.save_pretrained(path/f"seed_{seed}")
            save_scores(path/f"main_validation_{seed}.jsonl",scores(model,tokenizer,validation,32))
            save_scores(path/f"main_test_{seed}.jsonl",scores(model,tokenizer,test,32))
            write_json(path/f"main_training_{seed}.json",stats)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        predictions={}
        test_predictions,validation_predictions=[],[]
        folds=split_oof(fixed["train"],entry["training_normalized_question_groups"],SEEDS[0])
        for idx,fold in enumerate(folds):
            qfit,qearly,qout=map(set,(fold["fit"],fold["early"],fold["holdout"]))
            fit_rows=[r for r in train if r["question_id"] in qfit]
            early_rows=[r for r in train if r["question_id"] in qearly]
            holdout_rows=[r for r in inventory if r["question_id"] in qout]
            model,stats=fit(base,tokenizer,fit_rows,early_rows,entry["oof_config"],SEEDS[0])
            held=scores(model,tokenizer,holdout_rows,32)
            assert held.keys().isdisjoint(predictions.keys())
            predictions.update(held)
            test_predictions.append(scores(model,tokenizer,test,32))
            validation_predictions.append(scores(model,tokenizer,validation,32))
            write_json(path/f"fold_{idx}.json",dict(membership=fold,training=stats))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert predictions.keys()=={key(r) for r in inventory if r["question_id"] in train_ids}
        save_scores(path/"oof_train.jsonl",predictions)
        save_scores(path/"oof_validation_three_fold_mean.jsonl",fold_average(validation_predictions))
        save_scores(path/"oof_test_three_fold_mean.jsonl",fold_average(test_predictions))
    write_json(out/"lora_completed.json",dict(main_runs=9,oof_runs=9,revision=BGE_SHA))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("frozen","lora"))
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
