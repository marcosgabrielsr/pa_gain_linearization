set -a; . ./.env; set +a
REMOTE=${XEON_HOST:?defina XEON_HOST no .env}
JUMP=${XEON_JUMP:?defina XEON_JUMP no .env}
R=pa_gain_linearization/results/APA_200MHz
OUT=results/models

mkdir -p $OUT/pa $OUT/dpd

# LSTM do PA
ssh -J $JUMP $REMOTE "cd $R && tar cf - best_model.pt2 scalers.json best_params.json linear_gain.json" \
  | tar xvf - -C $OUT/pa

# DPD
ssh -J $JUMP $REMOTE "cd $R/dpd && tar cf - best_model.pt2 scalers.json best_params.json" \
  | tar xvf - -C $OUT/dpd
