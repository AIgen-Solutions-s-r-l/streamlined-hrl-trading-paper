# SMOKE RUN: NOT A RESULT

Tiny budget on CPU: this only shows that the pipeline runs end to end. No number here is evidence about any method.

# XL xl3 summary (smoke)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | m | hourly | all | 2 | -0.1398 | 0.1782 | 0.1715 | 0.07214 | 1.098 | 13.19 | 1.292 | 20.56 | 0 | 0.01612 | 0.9922 | 0 |
| buy_and_hold | m | hourly | base | 2 | 0.0072 | 0.02911 | 0.03227 | 0.008989 | 0.9972 | 13.19 | 1.292 | 20.56 | 0 | 0.01112 | 0.9922 | 0 |
| buy_and_hold | m | hourly | corr_breakdown | 2 | 0.0101 | 0.01933 | 0.008805 | 0.007106 | 0.9953 | 13.19 | 1.292 | 20.56 | 0 | 0.01159 | 0.9922 | 0 |
| buy_and_hold | m | hourly | crash | 2 | -0.1512 | 0.1823 | 0.1943 | 0.07259 | 1.103 | 13.19 | 1.292 | 20.56 | 0 | 0.01222 | 0.9922 | 0 |
| buy_and_hold | m | hourly | liquidity_drought | 2 | 0.0072 | 0.02911 | 0.03227 | 0.008989 | 0.9972 | 13.19 | 1.292 | 20.56 | 0 | 0.01112 | 0.9922 | 0 |
| buy_and_hold | m | hourly | vol_shift | 2 | 0.02494 | 0.04743 | 0.04663 | 0.01405 | 0.9912 | 13.19 | 1.292 | 20.56 | 0 | 0.0133 | 0.9922 | 0 |
| cash | m | hourly | all | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | base | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | corr_breakdown | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | crash | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | liquidity_drought | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | vol_shift | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| equal_weight | m | hourly | all | 2 | -0.1407 | 0.1785 | 0.1717 | 0.07222 | 1.141 | 14.28 | 1.288 | 30.25 | 0 | 0.01616 | 0.9922 | 0 |
| equal_weight | m | hourly | base | 2 | 0.007123 | 0.02915 | 0.03233 | 0.008992 | 1.014 | 13.25 | 1.292 | 29.94 | 0 | 0.01112 | 0.9921 | 0 |
| equal_weight | m | hourly | corr_breakdown | 2 | 0.009889 | 0.01939 | 0.008952 | 0.007108 | 1.012 | 13.26 | 1.292 | 30 | 0 | 0.01159 | 0.9921 | 0 |
| equal_weight | m | hourly | crash | 2 | -0.1513 | 0.1826 | 0.1949 | 0.07266 | 1.139 | 13.37 | 1.292 | 30.31 | 0 | 0.01223 | 0.9921 | 0 |
| equal_weight | m | hourly | liquidity_drought | 2 | 0.007098 | 0.02916 | 0.03236 | 0.008992 | 1.014 | 13.5 | 1.292 | 29.94 | 0 | 0.01112 | 0.9922 | 0 |
| equal_weight | m | hourly | vol_shift | 2 | 0.02478 | 0.0474 | 0.04677 | 0.01405 | 1.011 | 13.29 | 1.292 | 29.88 | 0 | 0.01329 | 0.9921 | 0 |
| hrl2@h128T72 | m | hourly | all | 4 | -0.0702 | 0.0902 | 0.0858 | 0.03584 | 0.5602 | 10.4 | 0.2746 | 19.88 | 481 | 0.02748 | 0.4821 | 0 |
| hrl2@h128T72 | m | hourly | base | 4 | 0.003289 | 0.01458 | 0.01575 | 0.00449 | 0.5051 | 8.886 | 0.2746 | 18.69 | 481 | 0.01671 | 0.488 | 0 |
| hrl2@h128T72 | m | hourly | corr_breakdown | 4 | 0.004757 | 0.009654 | 0.004038 | 0.003514 | 0.5049 | 8.869 | 0.2746 | 18.72 | 481 | 0.0173 | 0.4883 | 0 |
| hrl2@h128T72 | m | hourly | crash | 4 | -0.07585 | 0.09227 | 0.09804 | 0.03613 | 0.5609 | 9.187 | 0.2746 | 19.84 | 481 | 0.02287 | 0.4812 | 0 |
| hrl2@h128T72 | m | hourly | liquidity_drought | 4 | 0.003279 | 0.01459 | 0.01576 | 0.004491 | 0.5051 | 8.987 | 0.2746 | 18.69 | 481 | 0.01671 | 0.488 | 0 |
| hrl2@h128T72 | m | hourly | vol_shift | 4 | 0.0119 | 0.02408 | 0.02308 | 0.007034 | 0.5061 | 9.063 | 0.2746 | 18.97 | 481 | 0.02012 | 0.4889 | 0 |
| hrl2@h256T168 | m | hourly | all | 4 | -0.07017 | 0.09016 | 0.08578 | 0.03582 | 0.5601 | 10.4 | 0.2747 | 19.88 | 481 | 0.02748 | 0.4819 | 0 |
| hrl2@h256T168 | m | hourly | base | 4 | 0.00329 | 0.01457 | 0.01574 | 0.004488 | 0.5048 | 8.872 | 0.2747 | 18.66 | 481 | 0.0167 | 0.4878 | 0 |
| hrl2@h256T168 | m | hourly | corr_breakdown | 4 | 0.004752 | 0.009651 | 0.004038 | 0.003512 | 0.5047 | 8.855 | 0.2747 | 18.81 | 481 | 0.01727 | 0.4881 | 0 |
| hrl2@h256T168 | m | hourly | crash | 4 | -0.07582 | 0.09224 | 0.09799 | 0.03612 | 0.5608 | 9.178 | 0.2747 | 19.88 | 481 | 0.02286 | 0.4811 | 0 |
| hrl2@h256T168 | m | hourly | liquidity_drought | 4 | 0.00328 | 0.01458 | 0.01575 | 0.004489 | 0.5048 | 8.973 | 0.2747 | 18.66 | 481 | 0.0167 | 0.4878 | 0 |
| hrl2@h256T168 | m | hourly | vol_shift | 4 | 0.0119 | 0.02407 | 0.02306 | 0.007031 | 0.5059 | 9.043 | 0.2747 | 18.84 | 481 | 0.0201 | 0.4887 | 0 |
| hrl2@h64T24 | m | hourly | all | 4 | -0.07017 | 0.09016 | 0.08578 | 0.03582 | 0.5601 | 10.4 | 0.2745 | 19.88 | 481 | 0.02747 | 0.4819 | 0 |
| hrl2@h64T24 | m | hourly | base | 4 | 0.003287 | 0.01457 | 0.01574 | 0.004488 | 0.5048 | 8.869 | 0.2745 | 18.69 | 481 | 0.01669 | 0.4877 | 0 |
| hrl2@h64T24 | m | hourly | corr_breakdown | 4 | 0.004751 | 0.00965 | 0.004038 | 0.003512 | 0.5047 | 8.851 | 0.2745 | 18.75 | 481 | 0.01727 | 0.488 | 0 |
| hrl2@h64T24 | m | hourly | crash | 4 | -0.07581 | 0.09224 | 0.098 | 0.03612 | 0.5608 | 9.172 | 0.2745 | 19.88 | 481 | 0.02286 | 0.4811 | 0 |
| hrl2@h64T24 | m | hourly | liquidity_drought | 4 | 0.003277 | 0.01458 | 0.01575 | 0.004488 | 0.5048 | 8.969 | 0.2745 | 18.69 | 481 | 0.01669 | 0.4877 | 0 |
| hrl2@h64T24 | m | hourly | vol_shift | 4 | 0.01189 | 0.02406 | 0.02306 | 0.00703 | 0.5058 | 9.036 | 0.2745 | 18.97 | 481 | 0.02011 | 0.4887 | 0 |
| hrl2_filter@h64T24 | m | hourly | all | 4 | -0.07019 | 0.0902 | 0.0858 | 0.03584 | 0.5606 | 10.41 | 0.2745 | 19.88 | 481 | 0.0275 | 0.4823 | 0 |
| hrl2_filter@h64T24 | m | hourly | base | 4 | 0.003292 | 0.01458 | 0.01574 | 0.00449 | 0.505 | 8.875 | 0.2745 | 18.69 | 481 | 0.0167 | 0.4879 | 0 |
| hrl2_filter@h64T24 | m | hourly | corr_breakdown | 4 | 0.004752 | 0.009655 | 0.004043 | 0.003514 | 0.5048 | 8.859 | 0.2745 | 18.78 | 481 | 0.01727 | 0.4883 | 0 |
| hrl2_filter@h64T24 | m | hourly | crash | 4 | -0.07584 | 0.09227 | 0.09802 | 0.03613 | 0.5611 | 9.182 | 0.2745 | 19.88 | 481 | 0.02288 | 0.4813 | 0 |
| hrl2_filter@h64T24 | m | hourly | liquidity_drought | 4 | 0.003282 | 0.01458 | 0.01575 | 0.00449 | 0.505 | 8.975 | 0.2745 | 18.69 | 481 | 0.0167 | 0.4879 | 0 |
| hrl2_filter@h64T24 | m | hourly | vol_shift | 4 | 0.0119 | 0.02408 | 0.02307 | 0.007034 | 0.506 | 9.052 | 0.2745 | 18.81 | 481 | 0.02012 | 0.4889 | 0 |
| hrl2_no_eltra | m | hourly | all | 4 | -0.07028 | 0.0903 | 0.08591 | 0.03588 | 0.561 | 10.43 | 0.2757 | 19.97 | 481 | 0.02753 | 0.4828 | 0 |
| hrl2_no_eltra | m | hourly | base | 4 | 0.003303 | 0.0146 | 0.01576 | 0.004496 | 0.5058 | 8.92 | 0.2757 | 18.62 | 481 | 0.01676 | 0.4888 | 0 |
| hrl2_no_eltra | m | hourly | corr_breakdown | 4 | 0.004761 | 0.009668 | 0.004046 | 0.003517 | 0.5057 | 8.9 | 0.2757 | 18.66 | 481 | 0.01733 | 0.4891 | 0 |
| hrl2_no_eltra | m | hourly | crash | 4 | -0.07594 | 0.09239 | 0.09815 | 0.03618 | 0.5618 | 9.222 | 0.2757 | 19.88 | 481 | 0.02291 | 0.482 | 0 |
| hrl2_no_eltra | m | hourly | liquidity_drought | 4 | 0.003293 | 0.01461 | 0.01577 | 0.004496 | 0.5058 | 9.022 | 0.2757 | 18.62 | 481 | 0.01676 | 0.4888 | 0 |
| hrl2_no_eltra | m | hourly | vol_shift | 4 | 0.01193 | 0.0241 | 0.0231 | 0.007041 | 0.5068 | 9.087 | 0.2757 | 19.12 | 481 | 0.02018 | 0.4897 | 0 |
| hrl2_no_eltra_stress | m | hourly | all | 4 | -0.07033 | 0.09039 | 0.08602 | 0.03592 | 0.5624 | 10.44 | 0.2729 | 19.94 | 481 | 0.02758 | 0.4837 | 0 |
| hrl2_no_eltra_stress | m | hourly | base | 4 | 0.003296 | 0.01461 | 0.01577 | 0.004499 | 0.5066 | 8.9 | 0.2729 | 18.69 | 481 | 0.01678 | 0.4892 | 0 |
| hrl2_no_eltra_stress | m | hourly | corr_breakdown | 4 | 0.004764 | 0.009677 | 0.004046 | 0.003519 | 0.5063 | 8.885 | 0.2729 | 18.88 | 481 | 0.01738 | 0.4895 | 0 |
| hrl2_no_eltra_stress | m | hourly | crash | 4 | -0.076 | 0.09248 | 0.09827 | 0.03621 | 0.5632 | 9.2 | 0.2729 | 19.88 | 481 | 0.02296 | 0.4829 | 0 |
| hrl2_no_eltra_stress | m | hourly | liquidity_drought | 4 | 0.003285 | 0.01462 | 0.01578 | 0.0045 | 0.5066 | 9.005 | 0.2729 | 18.69 | 481 | 0.01678 | 0.4892 | 0 |
| hrl2_no_eltra_stress | m | hourly | vol_shift | 4 | 0.01192 | 0.02413 | 0.02314 | 0.007049 | 0.5075 | 9.061 | 0.2729 | 18.75 | 481 | 0.0202 | 0.4901 | 0 |
| hrl2_stress@h64T24 | m | hourly | all | 4 | -0.07033 | 0.09037 | 0.08602 | 0.03591 | 0.5619 | 10.4 | 0.2723 | 19.88 | 481 | 0.02754 | 0.4834 | 0 |
| hrl2_stress@h64T24 | m | hourly | base | 4 | 0.003296 | 0.01461 | 0.01577 | 0.004499 | 0.5062 | 8.872 | 0.2723 | 18.72 | 481 | 0.01674 | 0.4892 | 0 |
| hrl2_stress@h64T24 | m | hourly | corr_breakdown | 4 | 0.004766 | 0.009679 | 0.004057 | 0.003519 | 0.506 | 8.855 | 0.2723 | 18.69 | 481 | 0.01732 | 0.4895 | 0 |
| hrl2_stress@h64T24 | m | hourly | crash | 4 | -0.07599 | 0.09246 | 0.09826 | 0.0362 | 0.5627 | 9.173 | 0.2723 | 19.88 | 481 | 0.02292 | 0.4825 | 0 |
| hrl2_stress@h64T24 | m | hourly | liquidity_drought | 4 | 0.003286 | 0.01462 | 0.01578 | 0.004499 | 0.5062 | 8.975 | 0.2723 | 18.72 | 481 | 0.01674 | 0.4892 | 0 |
| hrl2_stress@h64T24 | m | hourly | vol_shift | 4 | 0.01191 | 0.02414 | 0.02314 | 0.00705 | 0.5072 | 9.04 | 0.2723 | 18.88 | 481 | 0.02016 | 0.4901 | 0 |
| ma_10_50 | m | hourly | all | 2 | -0.04202 | 0.04748 | 0.0611 | 0.01906 | 2.982 | 34.42 | 6.345 | 140.8 | 0 | 0.006416 | 0.1232 | 0 |
| ma_10_50 | m | hourly | base | 2 | 0.001759 | 0.008836 | 0.01073 | 0.002646 | 3.504 | 26.37 | 0.08104 | 284.5 | 0 | 0.007237 | 0.2588 | 0 |
| ma_10_50 | m | hourly | corr_breakdown | 2 | 0.001478 | 0.006807 | 0.008281 | 0.002365 | 3.548 | 27.46 | -0.1922 | 297 | 0 | 0.008065 | 0.2702 | 0 |
| ma_10_50 | m | hourly | crash | 2 | -0.04307 | 0.04688 | 0.06198 | 0.01905 | 2.811 | 21.23 | 5.285 | 134.6 | 0 | 0.00591 | 0.1171 | 0 |
| ma_10_50 | m | hourly | liquidity_drought | 2 | -0.0009084 | 0.0107 | 0.01299 | 0.002696 | 3.508 | 52.99 | 0.07658 | 284.4 | 0 | 0.007235 | 0.2588 | 0 |
| ma_10_50 | m | hourly | vol_shift | 2 | 0.00381 | 0.01668 | 0.02072 | 0.004679 | 4.004 | 30.78 | 0.6319 | 299.9 | 0 | 0.007927 | 0.2732 | 0 |
| ma_5_20 | m | hourly | all | 2 | -0.03882 | 0.04478 | 0.05907 | 0.01494 | 4.821 | 97.72 | 0.2035 | 188 | 0 | 0.01136 | 0.1621 | 0 |
| ma_5_20 | m | hourly | base | 2 | -0.002247 | 0.01094 | 0.01279 | 0.002933 | 5.365 | 42.45 | 0.2965 | 276.4 | 0 | 0.01127 | 0.2436 | 0 |
| ma_5_20 | m | hourly | corr_breakdown | 2 | -0.00237 | 0.009023 | 0.01042 | 0.002508 | 5.365 | 41.79 | 2.234 | 277.7 | 0 | 0.01126 | 0.245 | 0 |
| ma_5_20 | m | hourly | crash | 2 | -0.03529 | 0.0419 | 0.05499 | 0.01527 | 4.767 | 37.28 | -3.254 | 178.7 | 0 | 0.01016 | 0.1531 | 0 |
| ma_5_20 | m | hourly | liquidity_drought | 2 | -0.009315 | 0.01624 | 0.02095 | 0.003136 | 5.374 | 113.1 | 0.2895 | 276.2 | 0 | 0.01125 | 0.2435 | 0 |
| ma_5_20 | m | hourly | vol_shift | 2 | -0.001346 | 0.01919 | 0.02886 | 0.004905 | 5.722 | 44.46 | -1.251 | 287.5 | 0 | 0.01264 | 0.2532 | 0 |
| mean_reversion_z2 | m | hourly | all | 2 | -0.02374 | 0.03697 | 0.0517 | 0.01443 | 1.364 | 26.36 | -3.905 | 57.94 | 0 | 0.005184 | 0.2542 | 0 |
| mean_reversion_z2 | m | hourly | base | 2 | -0.001152 | 0.005732 | 0.007335 | 0.00162 | 0.845 | 6.83 | 0.5451 | 31.5 | 0 | 0.001955 | 0.1481 | 0 |
| mean_reversion_z2 | m | hourly | corr_breakdown | 2 | 0.000832 | 0.003413 | 0.001597 | 0.001161 | 0.85 | 7.091 | 1.08 | 29.19 | 0 | 0.002172 | 0.1416 | 0 |
| mean_reversion_z2 | m | hourly | crash | 2 | -0.02506 | 0.03469 | 0.05767 | 0.0135 | 1.362 | 11.4 | -2.12 | 58.06 | 0 | 0.00399 | 0.2645 | 0 |
| mean_reversion_z2 | m | hourly | liquidity_drought | 2 | -0.002324 | 0.006407 | 0.008819 | 0.00169 | 0.8457 | 18.54 | 0.5462 | 31.5 | 0 | 0.001955 | 0.1481 | 0 |
| mean_reversion_z2 | m | hourly | vol_shift | 2 | 3.626e-05 | 0.007958 | 0.009329 | 0.002572 | 0.967 | 8.133 | 2.96 | 36.06 | 0 | 0.00253 | 0.1405 | 0 |
| momentum_12h | m | hourly | all | 2 | -0.03007 | 0.03559 | 0.04008 | 0.01254 | 2.241 | 59.5 | 2.503 | 107.2 | 0 | 0.006014 | 0.1315 | 0 |
| momentum_12h | m | hourly | base | 2 | 0.001918 | 0.006336 | 0.005789 | 0.001869 | 1.497 | 11.92 | -0.9131 | 82.81 | 0 | 0.003455 | 0.1747 | 0 |
| momentum_12h | m | hourly | corr_breakdown | 2 | 0.00156 | 0.005076 | 0.002743 | 0.001445 | 1.53 | 12.63 | 1.388 | 90.5 | 0 | 0.003813 | 0.1809 | 0 |
| momentum_12h | m | hourly | crash | 2 | -0.02755 | 0.03358 | 0.04525 | 0.013 | 1.833 | 15.31 | 5.842 | 80.38 | 0 | 0.004589 | 0.1183 | 0 |
| momentum_12h | m | hourly | liquidity_drought | 2 | -0.0002834 | 0.007767 | 0.008308 | 0.001961 | 1.498 | 33.94 | -0.9102 | 82.81 | 0 | 0.003458 | 0.1746 | 0 |
| momentum_12h | m | hourly | vol_shift | 2 | 0.002848 | 0.01472 | 0.02297 | 0.004394 | 2.172 | 18.18 | -1.404 | 134.2 | 0 | 0.005398 | 0.1923 | 0 |
| random | m | hourly | all | 2 | -0.01225 | 0.01524 | 0.01896 | 0.005742 | 0.2492 | 6.178 | 0.2968 | 18.62 | 0 | 0.001188 | 0.09014 | 0 |
| random | m | hourly | base | 2 | 6.01e-05 | 0.003186 | 0.003515 | 0.0009116 | 0.2489 | 1.617 | 0.2096 | 18.62 | 0 | 0.0005205 | 0.09517 | 0 |
| random | m | hourly | corr_breakdown | 2 | -3.73e-05 | 0.00233 | 0.001606 | 0.000702 | 0.2486 | 1.612 | 0.1775 | 18.62 | 0 | 0.0005394 | 0.09529 | 0 |
| random | m | hourly | crash | 2 | -0.0119 | 0.01503 | 0.01677 | 0.005633 | 0.2492 | 1.784 | 0.2596 | 18.62 | 0 | 0.000787 | 0.08993 | 0 |
| random | m | hourly | liquidity_drought | 2 | -0.0003322 | 0.003357 | 0.003929 | 0.0009217 | 0.2492 | 5.543 | 0.2095 | 18.62 | 0 | 0.0005204 | 0.09517 | 0 |
| random | m | hourly | vol_shift | 2 | 0.00224 | 0.006519 | 0.004468 | 0.001763 | 0.2495 | 1.652 | 0.2717 | 18.62 | 0 | 0.0008673 | 0.09561 | 0 |

## Sim-to-real (replay, folds' development test blocks)

| arm | units | real net return | sim base net return | gap (real - sim) |
|---|---|---|---|---|
| buy_and_hold | 2 | +0.0026 | +0.0072 | -0.0046 |
| cash | 2 | +0.0000 | +0.0000 | +0.0000 |
| equal_weight | 2 | +0.0027 | +0.0071 | -0.0044 |
| hrl2@h128T72 | 4 | +0.0012 | +0.0033 | -0.0021 |
| hrl2@h256T168 | 4 | +0.0012 | +0.0033 | -0.0021 |
| hrl2@h64T24 | 4 | +0.0012 | +0.0033 | -0.0021 |
| hrl2_no_eltra | 4 | +0.0012 | +0.0033 | -0.0021 |
| hrl2_no_eltra_stress | 4 | +0.0012 | +0.0033 | -0.0021 |
| hrl2_stress@h64T24 | 4 | +0.0012 | +0.0033 | -0.0021 |
| ma_10_50 | 2 | -0.0091 | +0.0018 | -0.0109 |
| ma_5_20 | 2 | -0.0167 | -0.0022 | -0.0145 |
| mean_reversion_z2 | 2 | +0.0009 | -0.0012 | +0.0021 |
| momentum_12h | 2 | -0.0066 | +0.0019 | -0.0085 |
| random | 2 | +0.0012 | +0.0001 | +0.0011 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| buy_and_hold | buy_and_hold | crash - base | m | max_drawdown | 2 | +0.15322 | [+0.037864, +0.26858] |
| buy_and_hold | buy_and_hold | crash - base | m | episode_cvar95 | 2 | +0.16199 | [+0.1472, +0.17678] |
| cash | cash | crash - base | m | max_drawdown | 2 | +0 | [+0, +0] |
| cash | cash | crash - base | m | episode_cvar95 | 2 | +0 | [+0, +0] |
| equal_weight | equal_weight | crash - base | m | max_drawdown | 2 | +0.15341 | [+0.036341, +0.27048] |
| equal_weight | equal_weight | crash - base | m | episode_cvar95 | 2 | +0.16258 | [+0.15209, +0.17307] |
| hrl2@h128T72 | hrl2@h128T72 | crash - base | m | max_drawdown | 4 | +0.077694 | [+0.068254, +0.087134] |
| hrl2@h128T72 | hrl2@h128T72 | crash - base | m | episode_cvar95 | 4 | +0.082289 | [+0.080707, +0.08387] |
| hrl2@h256T168 | hrl2@h256T168 | crash - base | m | max_drawdown | 4 | +0.077667 | [+0.068243, +0.087091] |
| hrl2@h256T168 | hrl2@h256T168 | crash - base | m | episode_cvar95 | 4 | +0.082248 | [+0.080627, +0.083869] |
| hrl2@h64T24 | hrl2@h64T24 | crash - base | m | max_drawdown | 4 | +0.077666 | [+0.068239, +0.087093] |
| hrl2@h64T24 | hrl2@h64T24 | crash - base | m | episode_cvar95 | 4 | +0.082264 | [+0.080659, +0.083869] |
| hrl2_filter@h64T24 | hrl2_filter@h64T24 | crash - base | m | max_drawdown | 4 | +0.077694 | [+0.068266, +0.087121] |
| hrl2_filter@h64T24 | hrl2_filter@h64T24 | crash - base | m | episode_cvar95 | 4 | +0.082282 | [+0.080711, +0.083854] |
| hrl2_no_eltra | hrl2_no_eltra | crash - base | m | max_drawdown | 4 | +0.077787 | [+0.068316, +0.087257] |
| hrl2_no_eltra | hrl2_no_eltra | crash - base | m | episode_cvar95 | 4 | +0.082386 | [+0.080796, +0.083975] |
| hrl2_no_eltra_stress | hrl2_no_eltra_stress | crash - base | m | max_drawdown | 4 | +0.077863 | [+0.068398, +0.087328] |
| hrl2_no_eltra_stress | hrl2_no_eltra_stress | crash - base | m | episode_cvar95 | 4 | +0.082502 | [+0.080942, +0.084062] |
| hrl2_stress@h64T24 | hrl2_stress@h64T24 | crash - base | m | max_drawdown | 4 | +0.077846 | [+0.068377, +0.087315] |
| hrl2_stress@h64T24 | hrl2_stress@h64T24 | crash - base | m | episode_cvar95 | 4 | +0.082491 | [+0.080885, +0.084097] |
| ma_10_50 | ma_10_50 | crash - base | m | max_drawdown | 2 | +0.038039 | [-0.051274, +0.12735] |
| ma_10_50 | ma_10_50 | crash - base | m | episode_cvar95 | 2 | +0.051253 | [-0.025948, +0.12845] |
| ma_5_20 | ma_5_20 | crash - base | m | max_drawdown | 2 | +0.030957 | [-0.02629, +0.088204] |
| ma_5_20 | ma_5_20 | crash - base | m | episode_cvar95 | 2 | +0.042201 | [-0.034168, +0.11857] |
| mean_reversion_z2 | mean_reversion_z2 | crash - base | m | max_drawdown | 2 | +0.028962 | [-0.0072687, +0.065193] |
| mean_reversion_z2 | mean_reversion_z2 | crash - base | m | episode_cvar95 | 2 | +0.050331 | [+0.011524, +0.089138] |
| momentum_12h | momentum_12h | crash - base | m | max_drawdown | 2 | +0.027245 | [+0.01536, +0.039129] |
| momentum_12h | momentum_12h | crash - base | m | episode_cvar95 | 2 | +0.039456 | [+0.032371, +0.046541] |
| random | random | crash - base | m | max_drawdown | 2 | +0.011844 | [+0.0029174, +0.020771] |
| random | random | crash - base | m | episode_cvar95 | 2 | +0.013252 | [-0.022161, +0.048665] |
| hrl2_stress@h64T24 | hrl2@h64T24 | crash | m | max_drawdown | 4 | +0.0002206 | [+6.5561e-05, +0.00037565] |
| hrl2_stress@h64T24 | hrl2@h64T24 | crash | m | episode_cvar95 | 4 | +0.0002589 | [+0.00010211, +0.00041569] |
| hrl2_no_eltra_stress | hrl2_no_eltra | crash | m | max_drawdown | 4 | +8.9995e-05 | [+5.9812e-05, +0.00012018] |
| hrl2_no_eltra_stress | hrl2_no_eltra | crash | m | episode_cvar95 | 4 | +0.00011972 | [+4.1265e-05, +0.00019818] |
| hrl2_stress@h64T24 | hrl2@h64T24 | base | m | net_return | 4 | +8.6625e-06 | [-8.9942e-05, +0.00010727] |
| hrl2_no_eltra_stress | hrl2_no_eltra | base | m | net_return | 4 | -7.0625e-06 | [-2.2944e-05, +8.8194e-06] |

## Decision latency (batch 1, ['cpu'], microseconds)

- hrl2_no_eltra_stress m/hourly: eoa p50 37 / p99 67 (33,027 params), spa p50 32 / p99 63 (97,709 params)
- hrl2_stress@h64T24 m/hourly: eoa p50 33 / p99 63 (30,339 params), spa p50 32 / p99 67 (43,949 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2_stress@h64T24 m/hourly: 768 ticks, 11,416 ticks/s, compile 2.6s
- fit hrl2_no_eltra_stress m/hourly: 768 ticks, 11,154 ticks/s, compile 2.7s
- ELTRA cache eval0/crash/m/h64T24_s0_vol: 3,840 windows, 73,145/s (incl. compile)
- ELTRA cache eval1/crash/m/h64T24_s0_vol: 3,840 windows, 67,547/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h64T24_s0_vol: 3,840 windows, 71,471/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h64T24_s0_vol: 3,840 windows, 69,649/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h64T24_s0_vol: 3,840 windows, 73,029/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h64T24_s0_vol: 3,840 windows, 72,149/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h64T24_s0_vol: 3,840 windows, 70,666/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h64T24_s0_vol: 3,840 windows, 69,653/s (incl. compile)
- ELTRA cache eval0/all/m/h64T24_s0_vol: 3,840 windows, 71,288/s (incl. compile)
- ELTRA cache eval1/all/m/h64T24_s0_vol: 3,840 windows, 67,383/s (incl. compile)
- ELTRA cache eval0/crash/m/h128T72_s0_vol: 3,840 windows, 17,157/s (incl. compile)
- ELTRA cache eval1/crash/m/h128T72_s0_vol: 3,840 windows, 16,570/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h128T72_s0_vol: 3,840 windows, 17,536/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h128T72_s0_vol: 3,840 windows, 16,520/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h128T72_s0_vol: 3,840 windows, 15,670/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h128T72_s0_vol: 3,840 windows, 17,654/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h128T72_s0_vol: 3,840 windows, 16,060/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h128T72_s0_vol: 3,840 windows, 15,987/s (incl. compile)
- ELTRA cache eval0/all/m/h128T72_s0_vol: 3,840 windows, 16,271/s (incl. compile)
- ELTRA cache eval1/all/m/h128T72_s0_vol: 3,840 windows, 15,767/s (incl. compile)
- ELTRA cache eval0/crash/m/h256T168_s0_vol: 3,840 windows, 4,135/s (incl. compile)
- ELTRA cache eval1/crash/m/h256T168_s0_vol: 3,840 windows, 3,749/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h256T168_s0_vol: 3,840 windows, 3,732/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h256T168_s0_vol: 3,840 windows, 3,746/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h256T168_s0_vol: 3,840 windows, 3,503/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h256T168_s0_vol: 3,840 windows, 3,788/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h256T168_s0_vol: 3,840 windows, 3,858/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h256T168_s0_vol: 3,840 windows, 3,552/s (incl. compile)
- ELTRA cache eval0/all/m/h256T168_s0_vol: 3,840 windows, 3,616/s (incl. compile)
- ELTRA cache eval1/all/m/h256T168_s0_vol: 3,840 windows, 3,498/s (incl. compile)
- ELTRA cache train_stress/random/m/h64T24_s0_vol: 7,680 windows, 19,777/s (incl. compile)
