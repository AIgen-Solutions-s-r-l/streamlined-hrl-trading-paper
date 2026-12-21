# XL xl3 summary (full)

**EXPLORATORY (docs/protocol-xl.md, DRAFT). Not a result of the paper; no claim may rest on it. Intervals are descriptive (unadjusted, no significance, no equivalence).**

Mean over units (seed x path set) of the per-unit mean over episodes (episode_cvar95: CVaR over the unit's episodes).

| arm | preset | cadence | condition | units | net_return | max_drawdown | episode_cvar95 | hourly_cvar95 | turnover | is_bps | opp_bps | orders_per_day | decisions_per_day | tracking_gap | gross | ruined |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buy_and_hold | m | hourly | all | 3 | -0.1429 | 0.3068 | 0.4454 | 0.02185 | 1.137 | 12.78 | 1.027 | 1.405 | 0 | 0.006539 | 0.9994 | 0 |
| buy_and_hold | m | hourly | base | 3 | 0.001236 | 0.1309 | 0.2153 | 0.01012 | 1.004 | 12.78 | 1.027 | 1.404 | 0 | 0.003874 | 0.9994 | 0 |
| buy_and_hold | m | hourly | corr_breakdown | 3 | 0.0009528 | 0.1269 | 0.2089 | 0.009817 | 1.004 | 12.78 | 1.027 | 1.404 | 0 | 0.003954 | 0.9994 | 0 |
| buy_and_hold | m | hourly | crash | 3 | -0.1597 | 0.2548 | 0.3443 | 0.01439 | 1.139 | 12.78 | 1.027 | 1.405 | 0 | 0.003949 | 0.9994 | 0 |
| buy_and_hold | m | hourly | liquidity_drought | 3 | 0.001236 | 0.1309 | 0.2153 | 0.01012 | 1.004 | 12.78 | 1.027 | 1.404 | 0 | 0.003874 | 0.9994 | 0 |
| buy_and_hold | m | hourly | vol_shift | 3 | 0.03074 | 0.2098 | 0.3309 | 0.01788 | 0.9974 | 12.78 | 1.027 | 1.405 | 0 | 0.006269 | 0.9994 | 0 |
| cash | m | hourly | all | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | base | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | corr_breakdown | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | crash | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | liquidity_drought | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cash | m | hourly | vol_shift | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| equal_weight | m | hourly | all | 3 | -0.1427 | 0.3079 | 0.4479 | 0.02197 | 2.001 | 18.36 | 1.025 | 19.89 | 0 | 0.006583 | 0.9994 | 0 |
| equal_weight | m | hourly | base | 3 | 0.001055 | 0.131 | 0.217 | 0.01012 | 1.486 | 14.92 | 1.027 | 19.22 | 0 | 0.003875 | 0.9994 | 0 |
| equal_weight | m | hourly | corr_breakdown | 3 | 0.000866 | 0.1269 | 0.2107 | 0.009814 | 1.5 | 15 | 1.027 | 19.25 | 0 | 0.003956 | 0.9994 | 0 |
| equal_weight | m | hourly | crash | 3 | -0.1598 | 0.2556 | 0.3468 | 0.01446 | 1.651 | 14.85 | 1.029 | 19.27 | 0 | 0.003969 | 0.9994 | 0 |
| equal_weight | m | hourly | liquidity_drought | 3 | 0.00097 | 0.131 | 0.217 | 0.01012 | 1.486 | 15.76 | 1.027 | 19.22 | 0 | 0.003875 | 0.9994 | 0 |
| equal_weight | m | hourly | vol_shift | 3 | 0.03038 | 0.2097 | 0.3338 | 0.01786 | 1.814 | 16.94 | 1.026 | 19.8 | 0 | 0.006274 | 0.9994 | 0 |
| hrl2@h128T72 | m | hourly | all | 15 | -0.02591 | 0.0607 | 0.09259 | 0.003756 | 0.5306 | 3.456 | 0.02733 | 16.44 | 481 | 0.004659 | 0.1745 | 0 |
| hrl2@h128T72 | m | hourly | base | 15 | 0.000308 | 0.02341 | 0.03968 | 0.001738 | 0.4382 | 2.655 | 0.02746 | 14.37 | 481 | 0.002537 | 0.1703 | 0 |
| hrl2@h128T72 | m | hourly | corr_breakdown | 15 | 0.0002856 | 0.02259 | 0.03879 | 0.001682 | 0.4388 | 2.659 | 0.02746 | 14.39 | 481 | 0.002554 | 0.1703 | 0 |
| hrl2@h128T72 | m | hourly | crash | 15 | -0.02861 | 0.04874 | 0.06862 | 0.002509 | 0.4594 | 2.726 | 0.02746 | 14.56 | 481 | 0.002921 | 0.1698 | 0 |
| hrl2@h128T72 | m | hourly | liquidity_drought | 15 | 0.0002851 | 0.02342 | 0.0397 | 0.001738 | 0.4382 | 2.885 | 0.02746 | 14.37 | 481 | 0.002537 | 0.1703 | 0 |
| hrl2@h128T72 | m | hourly | vol_shift | 15 | 0.005074 | 0.03872 | 0.06355 | 0.003029 | 0.5067 | 2.972 | 0.02743 | 16.25 | 481 | 0.004197 | 0.1751 | 0 |
| hrl2@h256T168 | m | hourly | all | 15 | -0.02568 | 0.06041 | 0.09214 | 0.003745 | 0.5289 | 3.442 | 0.02716 | 16.41 | 481 | 0.004653 | 0.1742 | 0 |
| hrl2@h256T168 | m | hourly | base | 15 | 0.0002977 | 0.02331 | 0.03954 | 0.00173 | 0.4349 | 2.637 | 0.02725 | 14.26 | 481 | 0.00253 | 0.1697 | 0 |
| hrl2@h256T168 | m | hourly | corr_breakdown | 15 | 0.0002768 | 0.02251 | 0.03866 | 0.001675 | 0.4355 | 2.64 | 0.02725 | 14.27 | 481 | 0.002547 | 0.1697 | 0 |
| hrl2@h256T168 | m | hourly | crash | 15 | -0.02842 | 0.04844 | 0.0682 | 0.002493 | 0.4557 | 2.706 | 0.02725 | 14.45 | 481 | 0.002909 | 0.169 | 0 |
| hrl2@h256T168 | m | hourly | liquidity_drought | 15 | 0.0002751 | 0.02332 | 0.03956 | 0.00173 | 0.4349 | 2.863 | 0.02725 | 14.26 | 481 | 0.00253 | 0.1697 | 0 |
| hrl2@h256T168 | m | hourly | vol_shift | 15 | 0.005101 | 0.03869 | 0.06351 | 0.003027 | 0.504 | 2.953 | 0.02722 | 16.22 | 481 | 0.0042 | 0.175 | 0 |
| hrl2@h64T24 | m | hourly | all | 15 | -0.026 | 0.06091 | 0.09304 | 0.003772 | 0.5359 | 3.497 | 0.0282 | 16.53 | 481 | 0.004669 | 0.1748 | 0 |
| hrl2@h64T24 | m | hourly | base | 15 | 0.000299 | 0.02346 | 0.0398 | 0.001742 | 0.4395 | 2.668 | 0.02833 | 14.37 | 481 | 0.002544 | 0.1707 | 0 |
| hrl2@h64T24 | m | hourly | corr_breakdown | 15 | 0.0002762 | 0.02265 | 0.03891 | 0.001686 | 0.4401 | 2.671 | 0.02833 | 14.39 | 481 | 0.00256 | 0.1707 | 0 |
| hrl2@h64T24 | m | hourly | crash | 15 | -0.02866 | 0.04884 | 0.06872 | 0.002514 | 0.4631 | 2.749 | 0.02833 | 14.62 | 481 | 0.002927 | 0.1702 | 0 |
| hrl2@h64T24 | m | hourly | liquidity_drought | 15 | 0.000276 | 0.02347 | 0.03982 | 0.001742 | 0.4395 | 2.899 | 0.02833 | 14.37 | 481 | 0.002544 | 0.1707 | 0 |
| hrl2@h64T24 | m | hourly | vol_shift | 15 | 0.00506 | 0.03883 | 0.06371 | 0.003039 | 0.5095 | 2.989 | 0.0283 | 16.31 | 481 | 0.004202 | 0.1752 | 0 |
| hrl2_filter@h64T24 | m | hourly | all | 15 | -0.02587 | 0.06074 | 0.09293 | 0.003764 | 0.5528 | 3.61 | 0.02966 | 16.66 | 481 | 0.004659 | 0.1744 | 0 |
| hrl2_filter@h64T24 | m | hourly | base | 15 | 0.0002954 | 0.02344 | 0.03978 | 0.001741 | 0.4591 | 2.77 | 0.02975 | 14.87 | 481 | 0.002537 | 0.1705 | 0 |
| hrl2_filter@h64T24 | m | hourly | corr_breakdown | 15 | 0.0002726 | 0.02264 | 0.03891 | 0.001686 | 0.4597 | 2.773 | 0.02975 | 14.88 | 481 | 0.002554 | 0.1705 | 0 |
| hrl2_filter@h64T24 | m | hourly | crash | 15 | -0.02854 | 0.04869 | 0.06857 | 0.002508 | 0.4797 | 2.837 | 0.02975 | 15.02 | 481 | 0.002918 | 0.1698 | 0 |
| hrl2_filter@h64T24 | m | hourly | liquidity_drought | 15 | 0.0002702 | 0.02345 | 0.0398 | 0.001741 | 0.4591 | 3.023 | 0.02975 | 14.87 | 481 | 0.002537 | 0.1705 | 0 |
| hrl2_filter@h64T24 | m | hourly | vol_shift | 15 | 0.005035 | 0.03872 | 0.06355 | 0.003031 | 0.5263 | 3.081 | 0.02972 | 16.46 | 481 | 0.004187 | 0.1746 | 0 |
| hrl2_no_eltra | m | hourly | all | 15 | -0.0297 | 0.07229 | 0.1134 | 0.004634 | 0.7765 | 5.045 | 0.0255 | 18.14 | 481 | 0.005641 | 0.2092 | 0 |
| hrl2_no_eltra | m | hourly | base | 15 | 0.0002961 | 0.02597 | 0.04419 | 0.001932 | 0.5698 | 3.205 | 0.02403 | 16.68 | 481 | 0.002824 | 0.1888 | 0 |
| hrl2_no_eltra | m | hourly | corr_breakdown | 15 | 0.0002706 | 0.02506 | 0.04323 | 0.001869 | 0.5684 | 3.198 | 0.02404 | 16.66 | 481 | 0.002842 | 0.1886 | 0 |
| hrl2_no_eltra | m | hourly | crash | 15 | -0.032 | 0.05469 | 0.07777 | 0.002842 | 0.6592 | 3.639 | 0.02511 | 17.02 | 481 | 0.003297 | 0.1915 | 0 |
| hrl2_no_eltra | m | hourly | liquidity_drought | 15 | 0.0002559 | 0.02599 | 0.04424 | 0.001932 | 0.5698 | 3.607 | 0.02403 | 16.68 | 481 | 0.002824 | 0.1888 | 0 |
| hrl2_no_eltra | m | hourly | vol_shift | 15 | 0.006041 | 0.04684 | 0.07745 | 0.003709 | 0.6923 | 3.785 | 0.02324 | 17.92 | 481 | 0.004999 | 0.2053 | 0 |
| hrl2_no_eltra_stress | m | hourly | all | 15 | -0.01664 | 0.04383 | 0.07036 | 0.00286 | 0.5551 | 3.346 | 0.01341 | 16.74 | 481 | 0.003662 | 0.13 | 0 |
| hrl2_no_eltra_stress | m | hourly | base | 15 | 0.0001688 | 0.01588 | 0.02668 | 0.001183 | 0.4441 | 2.376 | 0.01336 | 14.55 | 481 | 0.001849 | 0.1143 | 0 |
| hrl2_no_eltra_stress | m | hourly | corr_breakdown | 15 | 0.0001618 | 0.0154 | 0.02643 | 0.001151 | 0.4433 | 2.373 | 0.01335 | 14.53 | 481 | 0.001853 | 0.1141 | 0 |
| hrl2_no_eltra_stress | m | hourly | crash | 15 | -0.01819 | 0.03224 | 0.04592 | 0.001687 | 0.4771 | 2.526 | 0.01357 | 14.96 | 481 | 0.002132 | 0.1155 | 0 |
| hrl2_no_eltra_stress | m | hourly | liquidity_drought | 15 | 0.000143 | 0.01589 | 0.02671 | 0.001183 | 0.4441 | 2.635 | 0.01336 | 14.55 | 481 | 0.001849 | 0.1143 | 0 |
| hrl2_no_eltra_stress | m | hourly | vol_shift | 15 | 0.003711 | 0.02976 | 0.04916 | 0.002348 | 0.5246 | 2.742 | 0.01336 | 16.43 | 481 | 0.003284 | 0.1283 | 0 |
| hrl2_stress@h64T24 | m | hourly | all | 15 | -0.01507 | 0.03766 | 0.05872 | 0.002367 | 0.3957 | 2.415 | 0.01583 | 14.64 | 481 | 0.003089 | 0.1107 | 0 |
| hrl2_stress@h64T24 | m | hourly | base | 15 | 0.0001752 | 0.01499 | 0.02543 | 0.001111 | 0.3358 | 1.896 | 0.01583 | 11.85 | 481 | 0.001755 | 0.1088 | 0 |
| hrl2_stress@h64T24 | m | hourly | corr_breakdown | 15 | 0.0001646 | 0.01455 | 0.02513 | 0.001082 | 0.336 | 1.897 | 0.01583 | 11.88 | 481 | 0.001761 | 0.1088 | 0 |
| hrl2_stress@h64T24 | m | hourly | crash | 15 | -0.01697 | 0.03003 | 0.04283 | 0.001565 | 0.3493 | 1.948 | 0.01585 | 12.16 | 481 | 0.002 | 0.1086 | 0 |
| hrl2_stress@h64T24 | m | hourly | liquidity_drought | 15 | 0.0001609 | 0.015 | 0.02544 | 0.001111 | 0.3358 | 2.039 | 0.01583 | 11.85 | 481 | 0.001755 | 0.1088 | 0 |
| hrl2_stress@h64T24 | m | hourly | vol_shift | 15 | 0.003191 | 0.02493 | 0.04125 | 0.001941 | 0.3812 | 2.102 | 0.01583 | 14.33 | 481 | 0.002804 | 0.1111 | 0 |
| ma_10_50 | m | hourly | all | 3 | -0.05524 | 0.09372 | 0.145 | 0.0057 | 31.2 | 291.8 | 6.737 | 232.1 | 0 | 0.005657 | 0.2097 | 0 |
| ma_10_50 | m | hourly | base | 3 | -0.02005 | 0.04538 | 0.07312 | 0.00284 | 31.54 | 226.3 | 6.228 | 246.2 | 0 | 0.004649 | 0.2226 | 0 |
| ma_10_50 | m | hourly | corr_breakdown | 3 | -0.01987 | 0.04423 | 0.07001 | 0.002742 | 31.55 | 226.1 | 6.431 | 246.2 | 0 | 0.004655 | 0.2227 | 0 |
| ma_10_50 | m | hourly | crash | 3 | -0.05273 | 0.07328 | 0.108 | 0.003661 | 30.1 | 215.9 | 5.305 | 230.9 | 0 | 0.005018 | 0.2081 | 0 |
| ma_10_50 | m | hourly | liquidity_drought | 3 | -0.02721 | 0.05062 | 0.08035 | 0.002856 | 31.61 | 297.7 | 6.129 | 246.2 | 0 | 0.00462 | 0.2226 | 0 |
| ma_10_50 | m | hourly | vol_shift | 3 | -0.01497 | 0.06634 | 0.105 | 0.004993 | 32.54 | 233.2 | 8.791 | 247 | 0 | 0.005306 | 0.2238 | 0 |
| ma_5_20 | m | hourly | all | 3 | -0.08783 | 0.1186 | 0.1825 | 0.006023 | 64.1 | 615.8 | 12.87 | 252.6 | 0 | 0.01077 | 0.2202 | 0 |
| ma_5_20 | m | hourly | base | 3 | -0.04267 | 0.06088 | 0.09851 | 0.00293 | 65.09 | 478.4 | 16.24 | 258.9 | 0 | 0.009162 | 0.2265 | 0 |
| ma_5_20 | m | hourly | corr_breakdown | 3 | -0.04255 | 0.06003 | 0.09731 | 0.002834 | 65.07 | 478.3 | 15.48 | 258.9 | 0 | 0.009168 | 0.2265 | 0 |
| ma_5_20 | m | hourly | crash | 3 | -0.07702 | 0.09248 | 0.1407 | 0.003868 | 63.11 | 464.4 | 13.61 | 252.5 | 0 | 0.01014 | 0.2199 | 0 |
| ma_5_20 | m | hourly | liquidity_drought | 3 | -0.05767 | 0.07365 | 0.1126 | 0.00297 | 65.35 | 627.6 | 15.73 | 258.8 | 0 | 0.009023 | 0.2265 | 0 |
| ma_5_20 | m | hourly | vol_shift | 3 | -0.03747 | 0.07928 | 0.1343 | 0.005127 | 65.86 | 483.9 | 17.15 | 259.3 | 0 | 0.009934 | 0.227 | 0 |
| mean_reversion_z2 | m | hourly | all | 3 | -0.03942 | 0.08305 | 0.1503 | 0.005243 | 10.89 | 123.1 | 4.072 | 33.18 | 0 | 0.003096 | 0.2013 | 0 |
| mean_reversion_z2 | m | hourly | base | 3 | -0.008122 | 0.03467 | 0.06416 | 0.002419 | 10.89 | 93.17 | 2.397 | 32.17 | 0 | 0.002118 | 0.1946 | 0 |
| mean_reversion_z2 | m | hourly | corr_breakdown | 3 | -0.008319 | 0.0337 | 0.0624 | 0.002333 | 10.89 | 93.03 | 2.808 | 32.17 | 0 | 0.002124 | 0.1943 | 0 |
| mean_reversion_z2 | m | hourly | crash | 3 | -0.04055 | 0.06374 | 0.1107 | 0.003467 | 10.89 | 93.05 | 1.942 | 33.69 | 0 | 0.002395 | 0.2039 | 0 |
| mean_reversion_z2 | m | hourly | liquidity_drought | 3 | -0.01113 | 0.03615 | 0.06709 | 0.002428 | 10.89 | 123.2 | 2.374 | 32.17 | 0 | 0.002112 | 0.1946 | 0 |
| mean_reversion_z2 | m | hourly | vol_shift | 3 | -0.00174 | 0.05498 | 0.1029 | 0.00421 | 10.88 | 92.38 | 3.874 | 31.73 | 0 | 0.002773 | 0.1921 | 0 |
| momentum_12h | m | hourly | all | 3 | -0.05684 | 0.09362 | 0.1478 | 0.005577 | 28.79 | 309.1 | 8.52 | 130.5 | 0 | 0.00616 | 0.2057 | 0 |
| momentum_12h | m | hourly | base | 3 | -0.01314 | 0.03916 | 0.06299 | 0.002631 | 18.53 | 156 | 5.571 | 81.62 | 0 | 0.00368 | 0.2119 | 0 |
| momentum_12h | m | hourly | corr_breakdown | 3 | -0.01288 | 0.03791 | 0.06358 | 0.002542 | 18.51 | 155.8 | 5.521 | 81.64 | 0 | 0.003687 | 0.2119 | 0 |
| momentum_12h | m | hourly | crash | 3 | -0.04736 | 0.06865 | 0.1014 | 0.003516 | 18.74 | 157.9 | 5.5 | 82.09 | 0 | 0.004158 | 0.2055 | 0 |
| momentum_12h | m | hourly | liquidity_drought | 3 | -0.01821 | 0.04252 | 0.068 | 0.002645 | 18.55 | 206.6 | 5.491 | 81.61 | 0 | 0.003657 | 0.2119 | 0 |
| momentum_12h | m | hourly | vol_shift | 3 | -0.01358 | 0.06317 | 0.1073 | 0.004733 | 28.68 | 234.9 | 9.078 | 129.7 | 0 | 0.005485 | 0.2115 | 0 |
| random | m | hourly | all | 3 | -0.04638 | 0.1126 | 0.1766 | 0.007633 | 3.144 | 24.69 | 0.02877 | 23.43 | 0 | 0.002404 | 0.3283 | 0 |
| random | m | hourly | base | 3 | -0.001084 | 0.04696 | 0.08092 | 0.003487 | 3.133 | 18.01 | 0.03271 | 23.43 | 0 | 0.001298 | 0.3311 | 0 |
| random | m | hourly | corr_breakdown | 3 | -0.001227 | 0.04552 | 0.07761 | 0.003384 | 3.133 | 18.01 | 0.03925 | 23.43 | 0 | 0.001313 | 0.3311 | 0 |
| random | m | hourly | crash | 3 | -0.05245 | 0.08808 | 0.1304 | 0.004824 | 3.135 | 18 | 0.003569 | 23.43 | 0 | 0.001363 | 0.3286 | 0 |
| random | m | hourly | liquidity_drought | 3 | -0.001718 | 0.04721 | 0.08151 | 0.003488 | 3.134 | 24.35 | 0.03263 | 23.43 | 0 | 0.001298 | 0.3311 | 0 |
| random | m | hourly | vol_shift | 3 | 0.009189 | 0.0793 | 0.1285 | 0.0064 | 3.142 | 18.18 | 0.05244 | 23.43 | 0 | 0.002285 | 0.331 | 0 |

## Pre-declared contrasts (paired by unit; 95 % t-interval, descriptive)

| a | b | condition | preset | metric | units | mean diff | 95 % interval |
|---|---|---|---|---|---|---|---|
| buy_and_hold | buy_and_hold | crash - base | m | max_drawdown | 3 | +0.124 | [+0.11919, +0.12881] |
| buy_and_hold | buy_and_hold | crash - base | m | episode_cvar95 | 3 | +0.12897 | [+0.09854, +0.1594] |
| cash | cash | crash - base | m | max_drawdown | 3 | +0 | [+0, +0] |
| cash | cash | crash - base | m | episode_cvar95 | 3 | +0 | [+0, +0] |
| equal_weight | equal_weight | crash - base | m | max_drawdown | 3 | +0.12465 | [+0.11968, +0.12961] |
| equal_weight | equal_weight | crash - base | m | episode_cvar95 | 3 | +0.12985 | [+0.099997, +0.1597] |
| hrl2@h128T72 | hrl2@h128T72 | crash - base | m | max_drawdown | 15 | +0.02533 | [+0.022345, +0.028315] |
| hrl2@h128T72 | hrl2@h128T72 | crash - base | m | episode_cvar95 | 15 | +0.028934 | [+0.025557, +0.03231] |
| hrl2@h256T168 | hrl2@h256T168 | crash - base | m | max_drawdown | 15 | +0.025127 | [+0.022224, +0.028029] |
| hrl2@h256T168 | hrl2@h256T168 | crash - base | m | episode_cvar95 | 15 | +0.028661 | [+0.025354, +0.031969] |
| hrl2@h64T24 | hrl2@h64T24 | crash - base | m | max_drawdown | 15 | +0.025374 | [+0.022392, +0.028357] |
| hrl2@h64T24 | hrl2@h64T24 | crash - base | m | episode_cvar95 | 15 | +0.028913 | [+0.02554, +0.032287] |
| hrl2_filter@h64T24 | hrl2_filter@h64T24 | crash - base | m | max_drawdown | 15 | +0.025252 | [+0.022344, +0.02816] |
| hrl2_filter@h64T24 | hrl2_filter@h64T24 | crash - base | m | episode_cvar95 | 15 | +0.028794 | [+0.025543, +0.032044] |
| hrl2_no_eltra | hrl2_no_eltra | crash - base | m | max_drawdown | 15 | +0.028717 | [+0.026484, +0.030949] |
| hrl2_no_eltra | hrl2_no_eltra | crash - base | m | episode_cvar95 | 15 | +0.033575 | [+0.031052, +0.036099] |
| hrl2_no_eltra_stress | hrl2_no_eltra_stress | crash - base | m | max_drawdown | 15 | +0.016361 | [+0.015588, +0.017133] |
| hrl2_no_eltra_stress | hrl2_no_eltra_stress | crash - base | m | episode_cvar95 | 15 | +0.019244 | [+0.018389, +0.0201] |
| hrl2_stress@h64T24 | hrl2_stress@h64T24 | crash - base | m | max_drawdown | 15 | +0.015037 | [+0.014326, +0.015749] |
| hrl2_stress@h64T24 | hrl2_stress@h64T24 | crash - base | m | episode_cvar95 | 15 | +0.017402 | [+0.016562, +0.018242] |
| ma_10_50 | ma_10_50 | crash - base | m | max_drawdown | 3 | +0.027895 | [+0.025487, +0.030303] |
| ma_10_50 | ma_10_50 | crash - base | m | episode_cvar95 | 3 | +0.034895 | [+0.021424, +0.048367] |
| ma_5_20 | ma_5_20 | crash - base | m | max_drawdown | 3 | +0.031598 | [+0.027987, +0.035209] |
| ma_5_20 | ma_5_20 | crash - base | m | episode_cvar95 | 3 | +0.04222 | [+0.035388, +0.049052] |
| mean_reversion_z2 | mean_reversion_z2 | crash - base | m | max_drawdown | 3 | +0.029074 | [+0.026688, +0.031459] |
| mean_reversion_z2 | mean_reversion_z2 | crash - base | m | episode_cvar95 | 3 | +0.046551 | [+0.033346, +0.059757] |
| momentum_12h | momentum_12h | crash - base | m | max_drawdown | 3 | +0.029483 | [+0.025473, +0.033492] |
| momentum_12h | momentum_12h | crash - base | m | episode_cvar95 | 3 | +0.038379 | [+0.034227, +0.04253] |
| random | random | crash - base | m | max_drawdown | 3 | +0.041124 | [+0.039257, +0.04299] |
| random | random | crash - base | m | episode_cvar95 | 3 | +0.049446 | [+0.03498, +0.063911] |
| hrl2_stress@h64T24 | hrl2@h64T24 | crash | m | max_drawdown | 15 | -0.01881 | [-0.024753, -0.012868] |
| hrl2_stress@h64T24 | hrl2@h64T24 | crash | m | episode_cvar95 | 15 | -0.025884 | [-0.034218, -0.017549] |
| hrl2_no_eltra_stress | hrl2_no_eltra | crash | m | max_drawdown | 15 | -0.022452 | [-0.027317, -0.017587] |
| hrl2_no_eltra_stress | hrl2_no_eltra | crash | m | episode_cvar95 | 15 | -0.031844 | [-0.03856, -0.025128] |
| hrl2_stress@h64T24 | hrl2@h64T24 | base | m | net_return | 15 | -0.00012386 | [-0.00057423, +0.00032651] |
| hrl2_no_eltra_stress | hrl2_no_eltra | base | m | net_return | 15 | -0.00012728 | [-0.00062562, +0.00037105] |

## Decision latency (batch 1, ['NVIDIA GeForce RTX 4090'], microseconds)

- hrl2_no_eltra_stress m/hourly: eoa p50 114 / p99 140 (33,027 params), spa p50 110 / p99 156 (97,709 params)
- hrl2_stress@h64T24 m/hourly: eoa p50 112 / p99 135 (30,339 params), spa p50 124 / p99 158 (43,949 params)

## Throughput (this run's device; rates exclude compilation)

- fit hrl2_stress@h64T24 m/hourly: 9,953,280 ticks, 147,739 ticks/s, compile 14.6s
- fit hrl2_no_eltra_stress m/hourly: 9,953,280 ticks, 140,183 ticks/s, compile 14.7s
- fit hrl2_stress@h64T24 m/hourly: 9,953,280 ticks, 149,491 ticks/s, compile 15.8s
- fit hrl2_no_eltra_stress m/hourly: 9,953,280 ticks, 144,129 ticks/s, compile 15.0s
- fit hrl2_stress@h64T24 m/hourly: 4,976,640 ticks, 86,399 ticks/s, compile 14.1s
- fit hrl2_no_eltra_stress m/hourly: 4,976,640 ticks, 84,799 ticks/s, compile 14.0s
- ELTRA cache eval0/crash/m/h64T24_s0_vol: 1,440,000 windows, 640,315/s (incl. compile)
- ELTRA cache eval1/crash/m/h64T24_s0_vol: 1,440,000 windows, 645,408/s (incl. compile)
- ELTRA cache eval2/crash/m/h64T24_s0_vol: 1,440,000 windows, 637,000/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h64T24_s0_vol: 1,440,000 windows, 632,176/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h64T24_s0_vol: 1,440,000 windows, 633,356/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h64T24_s0_vol: 1,440,000 windows, 630,318/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h64T24_s0_vol: 1,440,000 windows, 632,584/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h64T24_s0_vol: 1,440,000 windows, 631,298/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h64T24_s0_vol: 1,440,000 windows, 634,233/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h64T24_s0_vol: 1,440,000 windows, 628,821/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h64T24_s0_vol: 1,440,000 windows, 632,136/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h64T24_s0_vol: 1,440,000 windows, 629,263/s (incl. compile)
- ELTRA cache eval0/all/m/h64T24_s0_vol: 1,440,000 windows, 629,857/s (incl. compile)
- ELTRA cache eval1/all/m/h64T24_s0_vol: 1,440,000 windows, 629,407/s (incl. compile)
- ELTRA cache eval2/all/m/h64T24_s0_vol: 1,440,000 windows, 622,841/s (incl. compile)
- ELTRA cache eval0/crash/m/h128T72_s0_vol: 1,440,000 windows, 368,315/s (incl. compile)
- ELTRA cache eval1/crash/m/h128T72_s0_vol: 1,440,000 windows, 366,928/s (incl. compile)
- ELTRA cache eval2/crash/m/h128T72_s0_vol: 1,440,000 windows, 370,294/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h128T72_s0_vol: 1,440,000 windows, 367,500/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h128T72_s0_vol: 1,440,000 windows, 366,416/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h128T72_s0_vol: 1,440,000 windows, 366,584/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h128T72_s0_vol: 1,440,000 windows, 366,410/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h128T72_s0_vol: 1,440,000 windows, 366,136/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h128T72_s0_vol: 1,440,000 windows, 368,128/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h128T72_s0_vol: 1,440,000 windows, 366,673/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h128T72_s0_vol: 1,440,000 windows, 368,037/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h128T72_s0_vol: 1,440,000 windows, 370,486/s (incl. compile)
- ELTRA cache eval0/all/m/h128T72_s0_vol: 1,440,000 windows, 366,264/s (incl. compile)
- ELTRA cache eval1/all/m/h128T72_s0_vol: 1,440,000 windows, 367,026/s (incl. compile)
- ELTRA cache eval2/all/m/h128T72_s0_vol: 1,440,000 windows, 364,597/s (incl. compile)
- ELTRA cache eval0/crash/m/h256T168_s0_vol: 1,440,000 windows, 111,735/s (incl. compile)
- ELTRA cache eval1/crash/m/h256T168_s0_vol: 1,440,000 windows, 111,766/s (incl. compile)
- ELTRA cache eval2/crash/m/h256T168_s0_vol: 1,440,000 windows, 111,463/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h256T168_s0_vol: 1,440,000 windows, 111,358/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h256T168_s0_vol: 1,440,000 windows, 111,265/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h256T168_s0_vol: 1,440,000 windows, 111,605/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h256T168_s0_vol: 1,440,000 windows, 111,586/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h256T168_s0_vol: 1,440,000 windows, 111,532/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h256T168_s0_vol: 1,440,000 windows, 111,395/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h256T168_s0_vol: 1,440,000 windows, 111,452/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h256T168_s0_vol: 1,440,000 windows, 111,388/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h256T168_s0_vol: 1,440,000 windows, 111,289/s (incl. compile)
- ELTRA cache eval0/all/m/h256T168_s0_vol: 1,440,000 windows, 111,345/s (incl. compile)
- ELTRA cache eval1/all/m/h256T168_s0_vol: 1,440,000 windows, 111,492/s (incl. compile)
- ELTRA cache eval2/all/m/h256T168_s0_vol: 1,440,000 windows, 111,397/s (incl. compile)
- ELTRA cache train_stress/random/m/h64T24_s0_vol: 33,177,600 windows, 2,745,884/s (incl. compile)
- ELTRA cache eval0/crash/m/h64T24_s0_vol: 720,000 windows, 639,866/s (incl. compile)
- ELTRA cache eval1/crash/m/h64T24_s0_vol: 720,000 windows, 644,558/s (incl. compile)
- ELTRA cache eval2/crash/m/h64T24_s0_vol: 720,000 windows, 650,448/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h64T24_s0_vol: 720,000 windows, 643,266/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h64T24_s0_vol: 720,000 windows, 648,244/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h64T24_s0_vol: 720,000 windows, 648,501/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 650,559/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 651,029/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 651,012/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 651,034/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 644,087/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 648,321/s (incl. compile)
- ELTRA cache eval0/all/m/h64T24_s0_vol: 720,000 windows, 647,269/s (incl. compile)
- ELTRA cache eval1/all/m/h64T24_s0_vol: 720,000 windows, 647,351/s (incl. compile)
- ELTRA cache eval2/all/m/h64T24_s0_vol: 720,000 windows, 647,040/s (incl. compile)
- ELTRA cache eval0/crash/m/h128T72_s0_vol: 720,000 windows, 369,650/s (incl. compile)
- ELTRA cache eval1/crash/m/h128T72_s0_vol: 720,000 windows, 371,358/s (incl. compile)
- ELTRA cache eval2/crash/m/h128T72_s0_vol: 720,000 windows, 371,255/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h128T72_s0_vol: 720,000 windows, 369,529/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h128T72_s0_vol: 720,000 windows, 369,015/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h128T72_s0_vol: 720,000 windows, 369,985/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 370,359/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 370,454/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 371,302/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 370,345/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 370,795/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 370,585/s (incl. compile)
- ELTRA cache eval0/all/m/h128T72_s0_vol: 720,000 windows, 369,279/s (incl. compile)
- ELTRA cache eval1/all/m/h128T72_s0_vol: 720,000 windows, 369,787/s (incl. compile)
- ELTRA cache eval2/all/m/h128T72_s0_vol: 720,000 windows, 369,900/s (incl. compile)
- ELTRA cache eval0/crash/m/h256T168_s0_vol: 720,000 windows, 112,738/s (incl. compile)
- ELTRA cache eval1/crash/m/h256T168_s0_vol: 720,000 windows, 112,707/s (incl. compile)
- ELTRA cache eval2/crash/m/h256T168_s0_vol: 720,000 windows, 112,319/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h256T168_s0_vol: 720,000 windows, 112,027/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h256T168_s0_vol: 720,000 windows, 111,880/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h256T168_s0_vol: 720,000 windows, 111,822/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 111,745/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 111,495/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 111,661/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 111,478/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 111,544/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 111,459/s (incl. compile)
- ELTRA cache eval0/all/m/h256T168_s0_vol: 720,000 windows, 111,261/s (incl. compile)
- ELTRA cache eval1/all/m/h256T168_s0_vol: 720,000 windows, 111,333/s (incl. compile)
- ELTRA cache eval2/all/m/h256T168_s0_vol: 720,000 windows, 111,370/s (incl. compile)
- ELTRA cache train_stress/random/m/h64T24_s0_vol: 33,177,600 windows, 2,639,932/s (incl. compile)
- ELTRA cache eval0/crash/m/h64T24_s0_vol: 720,000 windows, 623,550/s (incl. compile)
- ELTRA cache eval1/crash/m/h64T24_s0_vol: 720,000 windows, 629,767/s (incl. compile)
- ELTRA cache eval2/crash/m/h64T24_s0_vol: 720,000 windows, 627,573/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h64T24_s0_vol: 720,000 windows, 626,681/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h64T24_s0_vol: 720,000 windows, 624,127/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h64T24_s0_vol: 720,000 windows, 627,012/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 627,361/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 631,140/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h64T24_s0_vol: 720,000 windows, 629,170/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 631,035/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 630,168/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h64T24_s0_vol: 720,000 windows, 628,510/s (incl. compile)
- ELTRA cache eval0/all/m/h64T24_s0_vol: 720,000 windows, 628,694/s (incl. compile)
- ELTRA cache eval1/all/m/h64T24_s0_vol: 720,000 windows, 629,342/s (incl. compile)
- ELTRA cache eval2/all/m/h64T24_s0_vol: 720,000 windows, 627,840/s (incl. compile)
- ELTRA cache eval0/crash/m/h128T72_s0_vol: 720,000 windows, 359,265/s (incl. compile)
- ELTRA cache eval1/crash/m/h128T72_s0_vol: 720,000 windows, 359,803/s (incl. compile)
- ELTRA cache eval2/crash/m/h128T72_s0_vol: 720,000 windows, 359,985/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h128T72_s0_vol: 720,000 windows, 358,019/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h128T72_s0_vol: 720,000 windows, 357,757/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h128T72_s0_vol: 720,000 windows, 357,995/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 360,045/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 359,914/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h128T72_s0_vol: 720,000 windows, 360,097/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 360,084/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 359,670/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h128T72_s0_vol: 720,000 windows, 359,907/s (incl. compile)
- ELTRA cache eval0/all/m/h128T72_s0_vol: 720,000 windows, 358,815/s (incl. compile)
- ELTRA cache eval1/all/m/h128T72_s0_vol: 720,000 windows, 358,642/s (incl. compile)
- ELTRA cache eval2/all/m/h128T72_s0_vol: 720,000 windows, 357,678/s (incl. compile)
- ELTRA cache eval0/crash/m/h256T168_s0_vol: 720,000 windows, 110,903/s (incl. compile)
- ELTRA cache eval1/crash/m/h256T168_s0_vol: 720,000 windows, 110,775/s (incl. compile)
- ELTRA cache eval2/crash/m/h256T168_s0_vol: 720,000 windows, 110,560/s (incl. compile)
- ELTRA cache eval0/vol_shift/m/h256T168_s0_vol: 720,000 windows, 110,564/s (incl. compile)
- ELTRA cache eval1/vol_shift/m/h256T168_s0_vol: 720,000 windows, 110,371/s (incl. compile)
- ELTRA cache eval2/vol_shift/m/h256T168_s0_vol: 720,000 windows, 110,308/s (incl. compile)
- ELTRA cache eval0/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 110,155/s (incl. compile)
- ELTRA cache eval1/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 109,955/s (incl. compile)
- ELTRA cache eval2/liquidity_drought/m/h256T168_s0_vol: 720,000 windows, 109,995/s (incl. compile)
- ELTRA cache eval0/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 109,932/s (incl. compile)
- ELTRA cache eval1/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 109,873/s (incl. compile)
- ELTRA cache eval2/corr_breakdown/m/h256T168_s0_vol: 720,000 windows, 109,785/s (incl. compile)
- ELTRA cache eval0/all/m/h256T168_s0_vol: 720,000 windows, 109,651/s (incl. compile)
- ELTRA cache eval1/all/m/h256T168_s0_vol: 720,000 windows, 109,638/s (incl. compile)
- ELTRA cache eval2/all/m/h256T168_s0_vol: 720,000 windows, 109,688/s (incl. compile)
- ELTRA cache train_stress/random/m/h64T24_s0_vol: 33,177,600 windows, 2,637,732/s (incl. compile)
