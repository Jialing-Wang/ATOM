LANG=fr
ckpt=avg10
CHECKPOINT_FILENAME=checkpoint_${ckpt}.pt
RES_DIR=/data/zy2/wjl/CMOT-main/inference
MUSTC_ROOT=/data/zy2/wjl/CMOT-main/cmot/preprocess/data
ST_SAVE_DIR=/data/zy2/wjl/CMOT-main/cmot/ST/en-fr-2
lenpen=1.2
BEAM=8
python fairseq/fairseq_cli/generate.py ${MUSTC_ROOT}/en-${LANG} \
  --config-yaml config_st_raw_joint.yaml --gen-subset tst-COMMON_st_raw --task speech_to_text \
  --path ${ST_SAVE_DIR}/${CHECKPOINT_FILENAME} --lenpen ${lenpen} \
  --max-tokens 4000000 --max-source-positions 4000000 --beam $BEAM --scoring sacrebleu \
  > $RES_DIR/$res.${ckpt}.lp${lenpen}.beam-${BEAM}-zang-833
