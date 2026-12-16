# 跨节点行程的分段核查

本表按原版样本 ID 和人物定位全部 20 条跨节点行程。每个原区间全部按顺序拆开，合计 49 条相邻边。表中只列有出行方式证据的相邻边，其余方式均为 null。原版 7 条非空耗时都覆盖一路或整个观景过程，无法给出各段耗时，49 条相邻边的 travel_duration 均为 null。原值保留在本表，未重复填写或平均分配。

| 切块 ID | 人物 | 原边 | 原方式 | 原耗时 | 采用原方式的相邻边 | 本块依据 |
|---|---|---|---|---|---|---|
| DNL_003 | I | 4→7 | boat | null | 4→5、6→7 | 赴科隆的行程包含乘船和卸货。船上两笔相连的支出之间没有另述出行。 |
| benjamin_franklin_ch03_001 | I | 1→4 | boat | null | 1→2、3→4 | 乘船出行并接近岸边。救起乘客后随即翻看书籍，两者间没有单独移动的证据。 |
| benjamin_franklin_ch03_002 | I | 10→12 | rowing boat | null | 10→11、11→12 | 上船后划船，经小溪靠岸生火。两块均有对应原文。 |
| benjamin_franklin_ch03_003 | I | 2→4 | rowing boat | null | 2→3、3→4 | 上船后划船，经小溪靠岸生火。两块均有对应原文。 |
| benjamin_franklin_ch03_003 | I | 7→9 | on foot | null | 7→8、8→9 | 买面包后一路步行，边走边吃，最后回到码头喝水。 |
| benjamin_franklin_ch04_001 | I | 6→8 | vessel | about a fortnight | 6→7、7→8 | 乘船往波士顿，途中轮流排水。约两周为航程用时。 |
| benjamin_franklin_ch04_004 | I | 6→8 | null | null | 无 | 只说沿途收款，没有写明这段出行的方式。 |
| benjamin_franklin_ch06_001 | I | 3→5 | ship | null | 4→5 | 安排统舱铺位前是否已开航不清楚。船航行至 Newcastle 后上岸取信。 |
| benjamin_franklin_ch06_001 | I | 7→9 | ship | null | 7→8、8→9 | 询问信件后继续航程，途中在船舱用餐，抵达海峡时翻找信件。 |
| benjamin_franklin_ch19_008 | I | 1→3 | ship | null | 1→2、2→3 | 观测后扬帆，遇灯塔改变航向，随后望见 Falmouth。 |
| DM_014 | Winterbourne | 1→3 | steamer | not long | 1→2、2→3 | 乘汽船前往城堡，交谈在船上，参观在登岸后。原文仅评价整段航程不长。 |
| DM_014 | Daisy Miller | 1→3 | steamer | not long | 1→2、2→3 | 乘汽船前往城堡，交谈在船上，参观在登岸后。原文仅评价整段航程不长。 |
| RM_032 | I | 1→5 | wagon | eight and a half hours | 1→2、2→3、3→4、4→5 | 借马车出行，迷路后在半程扎营，随后继续驶近城镇并入住旅馆。八个半小时指全程。 |
| RM_032 | Dr. H. | 1→5 | wagon | eight and a half hours | 1→2、2→3、3→4、4→5 | 借马车出行，迷路后在半程扎营，随后继续驶近城镇并入住旅馆。八个半小时指全程。 |
| RM_085 | I | 2→4 | railroad baggage car | two hours | 3→4 | 入车厢到在车门处坐下没有独立位移证据。观景后铁路到达终点，改乘马车。两小时覆盖观景乘车过程。 |
| RM_093 | I | 2→4 | horseback | null | 无 | 骑马的表述描述分开前的同行。分开后雪中找路和抵达小屋均未明确写出交通方式。 |
| up_from_slavery_ch06_005 | I | 2→5 | steamboat | null | 2→3、4→5 | 坐汽船到 Washington。船上候餐、进餐厅两事之间只写船内走动。 |
| up_from_slavery_ch09_004 | Miss Davidson | 1→3 | boat | null | 1→2、2→3 | 乘船北行期间认识捐款人并交谈，抵达北方后继续募款。 |
| up_from_slavery_ch13_008 | Washington | 4→6 | train | null | 4→5、5→6 | 前往 Atlanta 的列车途中听见交谈，下车见接待人员。 |
| up_from_slavery_ch16_005 | I | 2→6 | steamer | ten days | 2→3、5→6 | 离开码头和抵达安特卫普可确定乘船。船上睡觉、婉拒主持和演说之间没有独立行程证据。十天是完整航程。 |
