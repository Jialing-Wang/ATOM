CUDA_VISIBLE_DEVICES=0,1,2,3
prob=0.2
# kl_weight=2
kl_weight=0.1
# MUSTC_ROOT=/data/zy2/wjl/CMOT-main/cmot/MUSTC/data
# 10h
MUSTC_ROOT=/data/zy2/wjl/CMOT-main/cmot/MUSTC/data
# MUSTC_ROOT=/data/zy2/wjl/CMOT-main/fairseq/cmot/preprocess/data
LANG=fr
ST_SAVE_DIR=/data/zy2/wjl/CMOT-main/cmot/model/en-fr-83h
HUBERT_MODEL=/data/zy2/wjl/CMOT-main/cmot/model/hubert_base_ls960.pt
MT_MODEL=/data/zy2/wjl/CMOT-main/fairseq/cmot/model/MT_model_zang/checkpoint_best.pt
LOG_DIR=/data/zy2/wjl/CMOT-main/cmot/model/en-fr-83h/log

python fairseq/fairseq_cli/train.py ${MUSTC_ROOT}/en-${LANG} \
    --no-progress-bar --fp16 --memory-efficient-fp16 \
    --config-yaml config_st_raw_joint.yaml --train-subset train_st_raw_joint --valid-subset dev_st_raw \
    --save-dir ${ST_SAVE_DIR} \
    --max-tokens 2000000 --max-source-positions 900000 --batch-size 32 --max-target-positions 1024  --max-tokens-text 4096 \
    --max-update 100000 --log-interval 10 --num-workers 4 \
    --adaptive-mixup --similarity-threshold 0.6 \
    --task speech_and_text --criterion label_smoothed_cross_entropy_otmix \
    --use-kl --kl-st --kl-mt --kl-weight ${kl_weight} \
    --use-ot --ot-type L2 --ot-position encoder_out --ot-window --ot-window-size 10 --mix-prob ${prob} \
    --label-smoothing 0.1 --report-accuracy \
    --arch hubert_ot_post --layernorm-embedding --optimizer adam --adam-betas '(0.9, 0.98)' \
    --lr 1e-4 --lr-scheduler inverse_sqrt --warmup-updates 10000 \
    --hubert-model-path ${HUBERT_MODEL} --mt-model-path ${MT_MODEL} \
    --clip-norm 0.0 --seed 1 --update-freq 2 \
    --tensorboard-logdir ${LOG_DIR} \
    --ddp-backend=legacy_ddp \
    --skip-invalid-size-inputs-valid-test \
    --skip-remainder-batch
    |& tee -a $LOG_DIR/train.log




# --required-batch-size-multiple 4 \
    #  --use-contrastive --contrastive-weight 0.9 --contrastive-temperature 0.05 --adaptive-mixup --similarity-threshold 0.6 \