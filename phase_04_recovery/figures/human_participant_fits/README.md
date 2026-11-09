# Original human SR fitted parameters

These are published estimates fitted to the real human trajectories: alpha_hat and gamma_hat. They are not known ground-truth human parameters or the manually chosen values used in synthetic parameter recovery. No new human refitting occurs in this plotting script.

[All-participant overview](../human_sr_fitted_parameters_by_participant.png) · [Vector PDF](../human_sr_fitted_parameters_by_participant.pdf) · [Full-precision CSV](../../results/human_sr_fitted_parameters.csv)

| Participant | Fitted alpha | Fitted gamma | Alpha within 1e-5 of upper bound |
|---|---:|---:|---|
| [P01](participant_01_sr_fitted_parameters.png) | 0.999996134 | 0.757570879 | Yes |
| [P02](participant_02_sr_fitted_parameters.png) | 0.893292149 | 0.788613422 | No |
| [P03](participant_03_sr_fitted_parameters.png) | 0.999996862 | 0.819192060 | Yes |
| [P04](participant_04_sr_fitted_parameters.png) | 0.964004874 | 0.809030558 | No |
| [P05](participant_05_sr_fitted_parameters.png) | 0.803955125 | 0.766779272 | No |
| [P06](participant_06_sr_fitted_parameters.png) | 0.812285205 | 0.845490080 | No |
| [P07](participant_07_sr_fitted_parameters.png) | 0.999999886 | 0.775881501 | Yes |
| [P08](participant_08_sr_fitted_parameters.png) | 0.999999917 | 0.765664358 | Yes |
| [P09](participant_09_sr_fitted_parameters.png) | 0.929270166 | 0.768823770 | No |
| [P10](participant_10_sr_fitted_parameters.png) | 0.824083193 | 0.840310641 | No |
| [P11](participant_11_sr_fitted_parameters.png) | 0.921163992 | 0.784374172 | No |
| [P12](participant_12_sr_fitted_parameters.png) | 0.975168225 | 0.754657728 | No |
| [P13](participant_13_sr_fitted_parameters.png) | 0.999998117 | 0.765430824 | Yes |
| [P14](participant_14_sr_fitted_parameters.png) | 0.935004119 | 0.756288233 | No |
| [P15](participant_15_sr_fitted_parameters.png) | 0.783515602 | 0.745294118 | No |
| [P16](participant_16_sr_fitted_parameters.png) | 0.999999897 | 0.796697581 | Yes |
| [P17](participant_17_sr_fitted_parameters.png) | 0.770097948 | 0.852803203 | No |
| [P18](participant_18_sr_fitted_parameters.png) | 0.913849624 | 0.751590001 | No |

Source: `data/raw/Modelling/SR/human_params.mat`, variable `ppt_params`, columns alpha then gamma. Rows map directly to participant indices in `humans`. Source checksums and CSV equality are verified in `results/human_fitted_parameters_validation.json`. No parameter uncertainty intervals are provided in the source file.
