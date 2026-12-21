# 三数据集：角度近邻与增强视图校正

筛选决定：`stop / none`；达到预设门槛的组合 0 个。seed 0 为探索性筛选，同一批图像上的换种子只检验重复性。

|数据集|seed|主干方法|读出规则|Acc|ECE|NLL|Brier|纠正 / 损坏（对同方法 clean）|
|---|---:|---|---|---:|---:|---:|---:|---:|
|Flower102|0|otpt|clean|69.31|3.41|1.653|0.413|0 / 0|
|Flower102|0|otpt|clean_zs_mix|68.82|2.62|1.607|0.417|33 / 45|
|Flower102|0|otpt|all_view_mix|69.06|3.31|1.596|0.415|66 / 72|
|Flower102|0|otpt|runner_up|68.98|3.86|1.655|0.414|58 / 66|
|Flower102|0|otpt|text_neighbor|69.96|3.03|1.650|0.409|35 / 19|
|Flower102|0|otpt|view_rank_only|69.02|3.69|1.743|0.417|64 / 71|
|Flower102|0|otpt|disagreement_mix|69.06|3.14|1.643|0.418|66 / 72|
|Flower102|0|atpt|clean|65.77|4.00|1.675|0.459|0 / 0|
|Flower102|0|atpt|clean_zs_mix|67.52|4.25|1.590|0.435|87 / 44|
|Flower102|0|atpt|all_view_mix|67.28|4.38|1.611|0.439|96 / 59|
|Flower102|0|atpt|runner_up|67.11|3.48|1.656|0.450|81 / 48|
|Flower102|0|atpt|text_neighbor|66.75|4.42|1.669|0.454|42 / 18|
|Flower102|0|atpt|view_rank_only|67.36|4.18|1.658|0.454|96 / 57|
|Flower102|0|atpt|disagreement_mix|67.28|4.67|1.652|0.452|96 / 59|
|DTD|0|otpt|clean|45.69|7.85|2.204|0.704|0 / 0|
|DTD|0|otpt|clean_zs_mix|46.34|6.27|2.098|0.687|59 / 48|
|DTD|0|otpt|all_view_mix|47.04|8.17|2.063|0.685|78 / 55|
|DTD|0|otpt|runner_up|46.34|8.59|2.198|0.701|56 / 45|
|DTD|0|otpt|text_neighbor|45.86|7.70|2.203|0.703|16 / 13|
|DTD|0|otpt|view_rank_only|47.10|7.57|2.121|0.698|78 / 54|
|DTD|0|otpt|disagreement_mix|47.04|7.14|2.140|0.692|78 / 55|
|DTD|0|atpt|clean|45.80|6.04|2.276|0.712|0 / 0|
|DTD|0|atpt|clean_zs_mix|45.51|5.54|2.128|0.694|43 / 48|
|DTD|0|atpt|all_view_mix|46.51|7.13|2.101|0.692|71 / 59|
|DTD|0|atpt|runner_up|45.92|6.30|2.267|0.706|40 / 38|
|DTD|0|atpt|text_neighbor|45.86|5.18|2.246|0.708|12 / 11|
|DTD|0|atpt|view_rank_only|46.39|6.23|2.148|0.703|68 / 58|
|DTD|0|atpt|disagreement_mix|46.51|4.99|2.194|0.703|71 / 59|
|Pets|0|otpt|clean|88.03|2.05|0.403|0.174|0 / 0|
|Pets|0|otpt|clean_zs_mix|88.53|3.34|0.417|0.174|36 / 18|
|Pets|0|otpt|all_view_mix|87.71|2.41|0.412|0.173|62 / 74|
|Pets|0|otpt|runner_up|87.84|2.09|0.402|0.175|63 / 70|
|Pets|0|otpt|text_neighbor|87.63|1.93|0.409|0.178|32 / 47|
|Pets|0|otpt|view_rank_only|87.65|2.23|0.436|0.180|60 / 74|
|Pets|0|otpt|disagreement_mix|87.71|2.33|0.411|0.176|62 / 74|
|Pets|0|atpt|clean|88.14|1.52|0.433|0.176|0 / 0|
|Pets|0|atpt|clean_zs_mix|88.12|2.95|0.433|0.174|20 / 21|
|Pets|0|atpt|all_view_mix|87.79|1.96|0.430|0.176|49 / 62|
|Pets|0|atpt|runner_up|87.71|2.19|0.435|0.179|45 / 61|
|Pets|0|atpt|text_neighbor|87.71|1.90|0.436|0.180|22 / 38|
|Pets|0|atpt|view_rank_only|87.82|1.91|0.458|0.181|49 / 61|
|Pets|0|atpt|disagreement_mix|87.79|1.68|0.436|0.178|49 / 62|
