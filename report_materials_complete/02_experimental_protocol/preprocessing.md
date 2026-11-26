# Preprocessing

The code is `src/swat_gapfill/gnn/data.py` (`load_plant`) and `masking.py` (`build_inputs`); copies are in `04_model_architecture/model_configurations/`.

1. **Source.** The processed 2015 recording (`Data/processed/swat_collection_v1/recordings/fb7bb0a9c10f86ad-dbc6f9.npz`) is used at its native 1 s resolution, with no resampling.
2. **Sensor scaling.** Each sensor gets z = (x − mean_train) / std_train, with the mean and std fitted on the **84 h training period only**. Group nodes get value 0.
   - The scaler is exported as `Data/shared/channels.csv` in the repository.
   - The physics phase converts predictions back to engineering units with the same scaler.
3. **Actuators.** Actuators stay categorical (0 = valve in transit, 1 = off/closed, 2 = on/open). They enter through a 4-dimensional learned state embedding, where state 3 means "not visible" (hidden or group node). Actuators are **not** scored and **not** reconstructed: the model has no actuator loss or actuator output.
4. **Per-node inputs**, built per window of 1,800 s:

   | Feature | Online | Offline |
   |---|---|---|
   | value (0 where hidden) | yes | yes |
   | visible flag | yes | yes |
   | log(1 + seconds since last visible) / log(1 + 1800) | yes | yes |
   | log(1 + seconds to next visible) / log(1 + 1800) | 0 | yes |
   | anchor (v2 only) | carry-forward | linear interpolation |
   | actuator state embedding | yes | yes |

   Hidden values are removed **before** any feature is computed; test `test_hidden_values_never_reach_inputs`.
5. **Unscored channels.** AIT401 and FIT504 are inputs but never targets. AIT401 *is* used as an input; it was excluded only from some edge-analysis regressions, because of its single 0 → 148.8 jump.
6. **Training only.** No statistic from the validation or test period enters preprocessing.
