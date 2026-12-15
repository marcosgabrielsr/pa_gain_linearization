set -a; . ./.env; set +a
REMOTE=${XEON_HOST:?defina XEON_HOST no .env}
JUMP=${XEON_JUMP:?defina XEON_JUMP no .env}
R=${XEON_RUN_DIR:?defina XEON_RUN_DIR no .env}
FIGS=${FIGS_DIR:?defina FIGS_DIR no .env}

# LSTM do PA
ssh -J $JUMP $REMOTE "cd $R/imagens && tar cf - \
    treino_validacao/lstm_history.png treino_validacao/lstm_architecture.png \
    teste/lstm_comparison.png teste/lstm_psd.png teste/constellation_256qam_lstm.png" \
  | tar xvf - --transform='s#.*/##' -C $FIGS

# DPD
ssh -J $JUMP $REMOTE "cd $R/dpd/imagens && tar cf - \
    treino_validacao/dpd_history.png treino_validacao/dpd_architecture.png \
    teste/pa_extrapolation.png teste/dpd_amam_ampm.png teste/dpd_gain.png \
    teste/dpd_psd.png teste/dpd_characteristic.png \
    teste/constellation_256qam_nodpd.png teste/constellation_256qam_dpd.png" \
  | tar xvf - --transform='s#.*/##' -C $FIGS
