# 出行边与活动复核记录

以下序号和人物顺序按修订前的 `9c0a2d2` 记录，便于对照。训练文件只包含修订后的答案。单端边按规则统一移除，无需逐条判定。其他修订均未跨文本块寻找端点。

## 原有的 35 条跨节点边

保留 20 条，删除 13 条，另有 2 条在删除中间节点后成为相邻边。按 ID 在 [全量文件](all.jsonl) 中查找同一行的 `text` 即可核对原文。

| 样本 ID | 划分 | 人物 | 原边 | 处理 | 原文依据或问题 |
| --- | --- | --- | --- | --- | --- |
| bellarion_ch34_002 | train | Bellarion | 1→3 | 删除 | 回述战事的时间和地点不明确，无法确认其与赴宴是同一段行程。 |
| DNL_001 | train | Albrecht Dürer | 2→5 | 删除 | 赠礼、在旅店消费与前往 Bamberg 的关系不明。 |
| DNL_001 | train | my wife | 2→4 | 删除 | 途中有多站，不能把共同付费与在 Schwarzach 住宿直接相连。 |
| DNL_003 | train | I | 4→7 | 保留 | 两笔花销发生在前往 Cologne 的船上，下船卸货为终点。 |
| DNL_011 | train | I | 49→53 | 删除 | 从 Aachen 分别前往 Julich 和 Duren，无法确定几笔购物属于哪段。 |
| DNL_012 | train | I | 34→37 | 删除 | 离开 Cologne 后原文有缺文，两笔支出未注明地点，不能确定是在同一段船程中。 |
| DNL_019 | train | I | 12→14 | 删除 | 无法证明参观鱼槽是在从宴会回家的路上。 |
| benjamin_franklin_ch03_001 | test | I | 1→4 | 保留 | 救人和翻看书籍都发生在渡船上。 |
| benjamin_franklin_ch03_002 | test | I | 10→12 | 保留 | 上船后帮忙划船，靠岸后生火等候天亮。 |
| benjamin_franklin_ch03_003 | test | I | 2→4 | 保留 | 同乘者协助划船，随后在 Cooper's Creek 生火。 |
| benjamin_franklin_ch03_003 | test | I | 7→9 | 保留 | 买面包后边走边吃，到码头喝水。 |
| benjamin_franklin_ch04_001 | test | I | 6→8 | 保留 | 船上轮流排水，抵达 Boston 后与家人团聚。 |
| benjamin_franklin_ch04_004 | test | I | 6→8 | 保留 | 文中明说去 Philadelphia 途中代收款项。 |
| benjamin_franklin_ch06_001 | test | I | 3→5 | 保留 | 途中在船上安排铺位，停靠 Newcastle 后取信。 |
| benjamin_franklin_ch06_001 | test | I | 7→9 | 保留 | 同一航程中在船舱用餐、交谈。 |
| benjamin_franklin_ch17_002 | test | the men | 4→6 | 删除 | 对闲日抱怨的概述不属于该次外出，未确认连续行程。 |
| benjamin_franklin_ch19_008 | test | I | 1→3 | 保留 | 航行途中看见灯塔，随后看见 Falmouth。 |
| CE_001 | validation | I | 4→6 | 删除 | 取睡袋前后的多次出访与聚餐无法归入同一趟行程。 |
| CE_024 | validation | the man who keeps rabbits | 2→4 | 删除 | 修士的常规作息列举多个去向，未明确这一次从兔舍去餐厅。 |
| CE_024 | validation | the man who keeps rabbits | 3→5 | 删除 | 没有交代从教堂直接回去睡觉的具体一次行程。 |
| CE_055 | validation | I | 2→8 | 删除 | 已有分段边，去掉覆盖同一路线的总边。全程耗时不分摊。 |
| DM_014 | validation | Winterbourne | 1→3 | 保留 | Winterbourne 在汽船上与 Daisy 交谈，登岸后安排参观。 |
| DM_014 | validation | Daisy Miller | 1→3 | 保留 | Daisy 在汽船上与 Winterbourne 交谈，随后参观城堡。 |
| RM_028 | train | I | 7→9 | 改为 7→8 | 原节点 8 只有返家方式。并入出行边，旧节点 9 重排为 8，保留四小时的回程。 |
| RM_032 | train | I | 1→5 | 保留 | 同一马车行程中迷路、在半途河边歇息，到旅馆后与同伴坐下。只保留总行程。 |
| RM_032 | train | Dr. H. | 1→5 | 保留 | Dr. H. 同乘马车并中途扎营。八个半小时是整趟行程的时长。 |
| RM_075 | train | I | 7→9 | 改为 7→8 | 原节点 8 概述过去 14 小时的饮食，未说明进食发生在这段路上。删除该节点，旧节点 9 重排为 8。 |
| RM_085 | train | I | 2→4 | 保留 | 从行李车向外观景，火车到站后换乘马车。 |
| RM_093 | train | I | 2→4 | 保留 | 风雪中寻找返回路线，之后抵达小屋。 |
| up_from_slavery_ch03_004 | train | I | 8→10 | 删除 | 多日卸货、买食物与夜宿的概述不能确定为一次出行。 |
| up_from_slavery_ch06_005 | train | I | 2→5 | 保留 | 陪护学生去 Washington，途中在汽船上等候用餐、被拒。 |
| up_from_slavery_ch09_004 | train | Miss Davidson | 1→3 | 保留 | Miss Davidson 北行途中在船上与捐赠者交谈。 |
| up_from_slavery_ch13_008 | train | Washington | 4→6 | 保留 | Washington 在从 Tuskegee 到 Atlanta 的火车上听到议论，到站后见接待人员。 |
| up_from_slavery_ch16_005 | train | I | 2→6 | 保留 | 船上睡觉、婉拒主持仪式、演讲都在同一航程内。十天只计航程。 |
| creeping_man_ch01_006 | train | Edith Presbury | 4→6 | 删除 | 未交代 Edith 得知 Bennett 离开旅馆的时间地点，不能据此认定为同一趟出行。 |

## 其他语义修订

删除节点后，后续序号及已有边同步重排。不保留没有活动的人物。表中未列出按统一规则删除的单端边。

| 样本 ID | 划分 | 原人物序号 | 人物 | 原标注位置 | 修改内容或原因 |
| --- | --- | --- | --- | --- | --- |
| lion_of_saint_mark_ch03_008 | train | 2 | Mr. Hammond | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| lion_of_saint_mark_ch03_008 | train | 3 | Signor Polani | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| little_novels_of_italy_ch07_003 | train | 1 | Can Grande II | 删除节点 4 | 被害是事件，未描述本人主动参与的活动 |
| little_novels_of_italy_ch07_003 | train | 1 | Can Grande II | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| little_novels_of_italy_ch07_003 | train | 2 | Ubaldo Baldinanza | 删除节点 4 | 被害是事件，未描述本人主动参与的活动 |
| little_novels_of_italy_ch07_003 | train | 2 | Ubaldo Baldinanza | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| agnes_of_sorrento_ch02_003 | train | 1 | Dame Elsie | 删除节点 1 | 多年前持续数月的供养背景 |
| agnes_of_sorrento_ch19_006 | train | 1 | Agnes | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| honour_of_savelli_ch11_004 | train | 1 | Signor Donati | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| honour_of_savelli_ch11_004 | train | 1 | Signor Donati | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| honour_of_savelli_ch11_004 | train | 1 | Signor Donati | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| honour_of_savelli_ch11_004 | train | 1 | Signor Donati | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| honour_of_savelli_ch24_002 | train | 1 | the narrator | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| leonora_dorco_ch30_007 | train | 1 | the prior | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| leonora_dorco_ch30_007 | train | 1 | the prior | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| marietta_ch15_009 | train | 3 | Marietta | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| romola_ch04_005 | test | 1 | Nello | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| romola_ch04_005 | test | 2 | the young Greek | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| romola_ch48_002 | test | 1 | Romola | 修订节点 1 | activity_name → Wrapped her mantle around herself，activity_start_time → in the morning |
| romola_ch48_002 | test | 1 | Romola | 修订节点 2 | activity_name → Looked out over the rooftops from the loggia |
| romola_ch48_002 | test | 1 | Romola | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| shame_of_motley_ch02_004 | train | 1 | The narrator | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| shame_of_motley_ch02_004 | train | 3 | The taverner's wife | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| lucretia_borgia_ch22_001 | validation | 14 | the bridal escort | 删除节点 2 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| lucretia_borgia_ch22_001 | validation | 14 | the bridal escort | 删除边 1→2 | 对应的端点不是独立活动，无法建立双端边 |
| lucretia_borgia_ch23_002 | validation | 1 | Johannes Lucas | 删除节点 2 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| lucretia_borgia_ch23_002 | validation | 1 | Johannes Lucas | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| lucretia_borgia_ch23_002 | validation | 2 | Girardus Saracenus | 删除节点 2 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| lucretia_borgia_ch23_002 | validation | 2 | Girardus Saracenus | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| lucretia_borgia_ch23_002 | validation | 14 | Cardinal Borgia | 删除节点 1 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| lucretia_borgia_ch23_003 | validation | 5 | Cardinal Borgia | 删除节点 1 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| romance_of_leonardo_ch117_002 | train | 1 | Monna Alvigia | 删除边 3→4 | 同一住家内被叫去照护，没有跨场所依据 |
| romance_of_leonardo_ch17_001 | train | 1 | Leonardo | 修订节点 1 | activity_name → Hand Giovanni a Latin book and ask him to read from the Gospel of John，activity_place → the scaffold in the convent refectory，activity_duration → null |
| strolling_saint_ch06_001 | train | 1 | The narrator | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| strolling_saint_ch10_001 | train | 1 | Agostino | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| mary_rowlandson_ch01_005 | train | 2 | Robert Pepper | 删除边 1→2 | 回忆早先疗伤，未交代接续的行程 |
| mary_rowlandson_ch01_028 | train | 1 | I | 修订节点 4 | activity_duration → null |
| benjamin_franklin_ch05_001 | test | 1 | I | 删除节点 4 | 三个月的饮食习惯，保留具体商议和准备活动 |
| benjamin_franklin_ch05_001 | test | 1 | I | 删除节点 6 | 跨多个时期的斋戒概述 |
| benjamin_franklin_ch05_001 | test | 2 | Keimer | 删除节点 3 | 三个月的饮食习惯，保留具体点餐及用餐活动 |
| benjamin_franklin_ch08_004 | test | 1 | I | 删除边 3→4 | 约一年后才取书回家，不能以当初捐书为返程起点 |
| benjamin_franklin_ch08_004 | test | 3 | club members | 删除边 1→2 | 约一年后才取书回家，不能以当初捐书为返程起点 |
| CE_011 | validation | 1 | I | 删除边 2→3 | 镇上景物描述与午餐之间没有明确行程 |
| CE_024 | validation | 2 | the man who keeps rabbits | 删除边 1→2 | 日常作息概述，未明确一次出行 |
| CE_024 | validation | 2 | the man who keeps rabbits | 删除边 2→3 | 多种日常去向，未明确一次出行 |
| CE_024 | validation | 2 | the man who keeps rabbits | 删除边 4→5 | 未明确用餐后直接回去睡觉 |
| IV_028 | train | 1 | I | 删除节点 6 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| IV_028 | train | 1 | I | 删除边 5→6 | 对应的端点不是独立活动，无法建立双端边 |
| IV_028 | train | 2 | the Cigarette | 删除节点 3 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| IV_028 | train | 2 | the Cigarette | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| IV_032 | train | 5 | Gaston Lafenestre | 删除节点 4 | 只交代剩余钱款和语言能力 |
| RM_007 | train | 1 | I | 删除边 7→8 | 同段沿途见闻，缺少另一次位移依据 |
| RM_007 | train | 1 | I | 删除边 8→9 | 同段沿途见闻，缺少另一次位移依据 |
| RM_008 | train | 1 | I | 删除节点 5 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_008 | train | 1 | I | 删除边 4→5 | 对应的端点不是独立活动，无法建立双端边 |
| RM_009 | train | 1 | I | 删除边 2→3 | 同段沿途见闻，缺少另一次位移依据 |
| RM_011 | train | 1 | I | 删除节点 2 | 经过 Fort Laramie 时感到寒冷，没有独立活动 |
| RM_011 | train | 1 | I | 合并行程 1→2 至原节点 3 | 原文同一列车旅程经过 Fort Laramie 至 Sherman，两端分别为沿途观察和在高点看山峰 |
| RM_011 | train | 1 | I | 删除边 2→3 | Fort Laramie 仅为经过地，合并到同一段铁路旅程 |
| RM_014 | train | 1 | I | 删除边 4→5 | 城镇作息概述与回叙试马之间没有确定的行程 |
| RM_016 | train | 1 | I | 修订节点 9 | activity_name → Found the river too rough and deep to ford |
| RM_016 | train | 1 | I | 修订节点 10 | activity_name → Found the canyon impassable |
| RM_018 | train | 1 | I | 修订节点 3 | activity_name → Returned and tried to engage the girl in conversation |
| RM_018 | train | 1 | I | 删除边 1→2 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_018 | train | 1 | I | 删除边 2→3 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_018 | train | 2 | the sixteen-year-old girl | 人物 | 使用块中称谓，去掉年龄修饰 |
| RM_022 | train | 1 | I | 删除节点 4 | 回小屋是位移，实际活动为随后在小屋听人讲话 |
| RM_022 | train | 1 | I | 合并行程 3→4 至原节点 5 | 文中明确写到从峡谷返回小屋，终点为当晚在小屋听 Chalmers 讲话 |
| RM_026 | train | 1 | I | 修订边 5→6 | travel_duration → null |
| RM_026 | train | 2 | Chalmers | 修订边 5→6 | travel_duration → null |
| RM_026 | train | 3 | Chalmers' wife | 修订边 3→4 | travel_duration → null |
| RM_027 | train | 1 | I | 删除节点 4 | 被马撞落是意外，非独立活动 |
| RM_027 | train | 1 | I | 修订节点 5 | activity_name → Found that the bear trail ended at a precipice |
| RM_027 | train | 1 | I | 修订节点 7 | activity_name → Corrected the direction after the party lost its way，activity_duration → null |
| RM_027 | train | 1 | I | 合并行程 3→4 至原节点 5 | 下马后沿沟谷前进至断崖，途中意外不单列 |
| RM_027 | train | 1 | I | 删除边 4→5 | 意外不单设节点，沿同一山路继续行进 |
| RM_027 | train | 2 | Chalmers | 修订节点 5 | activity_name → Found that the bear trail ended at a precipice |
| RM_027 | train | 2 | Chalmers | 修订节点 7 | activity_name → Led the party in the wrong direction until the narrator corrected him，activity_duration → null |
| RM_027 | train | 3 | Mrs. C. | 修订节点 3 | activity_name → Found that the bear trail ended at a precipice |
| RM_027 | train | 3 | Mrs. C. | 修订节点 5 | activity_name → Searched for the route with the party，activity_duration → null |
| RM_028 | train | 1 | I | 删除节点 8 | 只描述返程方式，归入出行边 |
| RM_028 | train | 3 | Mrs. Chalmers | 删除节点 4 | 途中跌落是意外，非独立活动 |
| RM_028 | train | 3 | Mrs. Chalmers | 合并行程 3→4 至原节点 5 | 从吃面包处下山到生火用餐处，途中跌落不另设端点 |
| RM_028 | train | 3 | Mrs. Chalmers | 删除边 4→5 | 跌落不单设节点，继续同一次下山行程 |
| RM_030 | train | 3 | Mrs. H. | 删除节点 7 | 死亡及被安葬是事件 |
| RM_032 | train | 1 | I | 修订节点 4 | activity_name → Observed frame houses and grain fields on the approach to Longmount，activity_place → the approach to Longmount |
| RM_032 | train | 2 | Dr. H. | 修订节点 4 | activity_place → the approach to Longmount |
| RM_034 | train | 1 | I | 删除边 5→6 | 同段沿途见闻，缺少另一次位移依据 |
| RM_036 | train | 2 | Rocky Mountain Jim | 删除节点 1 | 受伤背景，只保留本人向客人讲述的活动 |
| RM_036 | train | 2 | Rocky Mountain Jim | 删除节点 4 | 脚注中的受伤事件 |
| RM_037 | train | 12 | the sick man | 删除节点 1 | 仅交代病人躺在沙发上 |
| RM_037 | train | 13 | the middle-aged lady | 人物 | 使用块中称谓，去掉年龄修饰 |
| RM_042 | train | 1 | I | 删除边 4→5 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_042 | train | 2 | Jim | 删除边 5→6 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_042 | train | 3 | one of the young men | 删除边 3→4 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_044 | train | 1 | I | 删除边 1→2 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_044 | train | 2 | Jim | 删除边 1→2 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_044 | train | 3 | the young man who bled from the lungs | 删除边 1→2 | 攀爬本身已标为活动，没有另外的接驳行程 |
| RM_055 | train | 3 | Mr. Nugent | 删除节点 6 | 脚注中的离世事件 |
| RM_059 | train | 3 | Mr. D. | 删除节点 1 | 胡须结霜是身体状态 |
| RM_059 | train | 4 | Evans | 删除节点 1 | 仅说明卧病 |
| RM_060 | train | 1 | I | 删除边 10→11 | 同段沿途见闻，缺少另一次位移依据 |
| RM_061 | train | 1 | I | 删除边 3→4 | 同段沿途见闻，缺少另一次位移依据 |
| RM_062 | train | 5 | the man who brought Birdie | 删除节点 2 | 途中被马甩下来是意外，非独立活动 |
| RM_062 | train | 5 | the man who brought Birdie | 合并行程 1→2 至原节点 3 | 给 Birdie 装上马勒后骑马送达，桥上落马不另设端点 |
| RM_062 | train | 5 | the man who brought Birdie | 删除边 2→3 | 落马不单设节点，保留交马行程 |
| RM_063 | train | 4 | the lady from Laramie | 删除节点 1 | 只概述三个月的疗养经历 |
| RM_063 | train | 4 | the lady from Laramie | 删除边 1→2 | 对应的端点不是独立活动，无法建立双端边 |
| RM_065 | train | 3 | Miss Perry | 删除节点 1 | 概括三年旅行经历，保留本人讲述旅行的活动 |
| RM_065 | train | 4 | Miss Perry's family | 删除节点 1 | 概括三年旅行经历 |
| RM_068 | train | 4 | the dying young man | 删除节点 1 | 描述病情与离世，照护者的活动另有记录 |
| RM_075 | train | 1 | I | 删除节点 8 | 概括过去 14 小时的饮食，无法确定进食的序位 |
| RM_075 | train | 1 | I | 修订节点 9 | activity_name → Spotted a light and identified the cabin of the previous hosts’ daughter |
| RM_075 | train | 3 | the daughter's husband | 删除节点 1 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_076 | train | 1 | I | 删除边 2→3 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_076 | train | 1 | I | 删除边 3→4 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_076 | train | 1 | I | 删除边 5→6 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_076 | train | 1 | I | 删除边 6→7 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| RM_079 | train | 4 | the miner | 删除节点 1 | 仅说明患热病 |
| RM_080 | train | 3 | the fifteen-year-old boarder | 人物 | 使用块中称谓，去掉年龄修饰 |
| RM_084 | train | 1 | I | 删除边 6→7 | 街景介绍早于早餐，未写餐后巡视 |
| RM_085 | train | 1 | I | 修订节点 3 | activity_duration → null |
| RM_085 | train | 3 | the second passenger | 删除节点 4 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_085 | train | 3 | the second passenger | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| RM_085 | train | 4 | the third passenger | 删除节点 4 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_085 | train | 4 | the third passenger | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| RM_085 | train | 5 | the fourth passenger | 删除节点 4 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_085 | train | 5 | the fourth passenger | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| RM_087 | train | 1 | I | 删除节点 3 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| RM_087 | train | 1 | I | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| SS_004 | train | 4 | a child | 删除节点 1 | 以烫伤说明水温，没有可核实的儿童活动 |
| SS_020 | train | 9 | the eighty-year-old woman | 人物 | 使用块中称谓，去掉年龄修饰 |
| SS_044 | train | 1 | I | 删除边 3→4 | 烧水时在自家平台等候 |
| cranford_ch07_005 | test | 1 | The narrator | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cranford_ch07_005 | test | 1 | The narrator | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cranford_ch07_005 | test | 2 | Miss Pole | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cranford_ch07_005 | test | 3 | Miss Matty | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cranford_ch15_005 | test | 2 | Miss Matty | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| diary_of_a_nobody_ch02_004 | test | 1 | The diarist | 删除边 10→11 | 从家中扶手椅到门口应门 |
| diary_of_a_nobody_ch11_001 | test | 4 | Burwin-Fosselton | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| diary_of_a_nobody_ch11_003 | test | 1 | Mr. Pooter | 删除边 5→6 | 到家门口询问洗衣妇 |
| diary_of_a_nobody_ch18_003 | test | 1 | The narrator | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| diary_of_a_nobody_ch23_002 | test | 1 | Charles Pooter | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| diary_of_a_nobody_ch23_002 | test | 2 | Carrie | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| diary_of_a_nobody_ch23_002 | test | 3 | Sarah | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| mary_barton_ch03_007 | test | 1 | Mary's father | 边顺序 | 按起点和终点序号升序排列 |
| mary_barton_ch06_004 | test | 1 | John Barton | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| mary_prince_ch01_016 | validation | 1 | Molly | 删除节点 4 | 病卧期间的居住状态 |
| mary_prince_ch01_024 | validation | 1 | Molly | 删除节点 6 | 长期居住和康复状态 |
| mary_prince_ch01_025 | validation | 1 | I | 删除节点 1 | 长期居住和康复状态 |
| mary_prince_ch01_025 | validation | 1 | I | 修订节点 6 | activity_duration → null |
| mary_prince_ch01_025 | validation | 12 | Mrs. Forsyth | 修订节点 2 | activity_name → Hired the narrator，activity_duration → null |
| up_from_slavery_ch03_007 | train | 1 | I | 删除节点 2 | 两个月的留宿背景 |
| up_from_slavery_ch03_007 | train | 2 | Samuel C. Armstrong | 删除节点 2 | 两个月的留宿和工作概述 |
| up_from_slavery_ch06_001 | train | 1 | I | 删除节点 2 | 近三个月、多个地点的巡回演讲总述，未定位到单场 |
| up_from_slavery_ch06_001 | train | 1 | I | 删除边 1→2 | 对应的端点不是独立活动，无法建立双端边 |
| up_from_slavery_ch06_005 | train | 1 | I | 修订节点 2 | activity_name → Took charge of escorting a sick student to Washington，activity_place → Hampton |
| up_from_slavery_ch07_003 | train | 1 | I | 删除边 4→5 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| up_from_slavery_ch07_003 | train | 1 | I | 删除边 5→6 | 临时到屋外查看或等候再回屋，未形成独立出行 |
| up_from_slavery_ch09_003 | train | 1 | I | 删除节点 1 | 数月筹款过程，保留实际购地和取得地契 |
| up_from_slavery_ch15_013 | train | 1 | Booker Washington | 删除节点 1 | 概述三个月假期，不是一次具体活动 |
| up_from_slavery_ch15_013 | train | 2 | Mrs. Washington | 删除节点 1 | 概述三个月假期，不是一次具体活动 |
| up_from_slavery_ch17_001 | train | 1 | Booker T. Washington | 删除节点 2 | 近两个月的留宿背景，已保留迎接和谈话 |
| up_from_slavery_ch17_001 | train | 2 | General Armstrong | 删除节点 3 | 近两个月的留宿背景，已保留迎接和谈话 |
| creeping_man_ch01_001 | train | 2 | Sherlock Holmes | 修订节点 3 | activity_name → Sat thinking in his armchair，activity_duration → half an hour |
| lions_mane_ch01_005 | validation | 3 | Ian Murdoch | 删除节点 2 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| lions_mane_ch01_005 | validation | 3 | Ian Murdoch | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| lions_mane_ch01_009 | validation | 3 | Ian Murdoch | 删除节点 2 | 仅说明与学生同在，未交代具体活动 |
| lions_mane_ch01_009 | validation | 3 | Ian Murdoch | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| lions_mane_ch01_010 | validation | 4 | Ian Murdoch | 删除节点 1 | 仅说明在场 |
| lions_mane_ch01_010 | validation | 4 | Ian Murdoch | 删除边 1→2 | 删除仅说明在场的起点节点 |
| stetson_san_francisco_ch01_005 | validation | 1 | I | 删除节点 3 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| stetson_san_francisco_ch01_005 | validation | 1 | I | 删除边 2→3 | 对应的端点不是独立活动，无法建立双端边 |
| stetson_san_francisco_ch01_005 | validation | 1 | I | 删除边 3→4 | 对应的端点不是独立活动，无法建立双端边 |
| stetson_san_francisco_ch01_006 | validation | 6 | Dr. and Mrs. Whitney | 删除节点 1 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| stetson_san_francisco_ch01_016 | validation | 5 | Mrs. Oxnard | 删除节点 5 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| stetson_san_francisco_ch01_016 | validation | 5 | Mrs. Oxnard | 删除边 4→5 | 对应的端点不是独立活动，无法建立双端边 |
| stetson_san_francisco_ch01_016 | validation | 6 | her husband | 删除节点 5 | 仅有出发、经过、到达或返程，未交代在该处参与的独立活动 |
| stetson_san_francisco_ch01_016 | validation | 6 | her husband | 删除边 4→5 | 对应的端点不是独立活动，无法建立双端边 |
| ch02_013 | validation | 1 | Camilla of Parma | 删除节点 6 | 仅叙述被捕这一结果 |
| 14_001 | train | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| 17_001 | train | 1 | I | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 17_001 | train | 1 | I | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| 14_005 | validation | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_009 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 14_015 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_016 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_016 | train | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| 14_024 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_024 | train | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| 15_046 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 14_047 | validation | 1 | Marco | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 14_047 | validation | 1 | Marco | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| 14_047 | validation | 1 | Marco | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_047 | validation | 1 | Marco | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| 17_050 | train | 1 | Elias Wren | 修订节点 7 | activity_name → emptied the sack of dry rubbish，activity_start_time → null，activity_duration → null |
| 17_050 | train | 1 | Elias Wren | 修订边 2→3 | travel_duration → null |
| 17_050 | train | 1 | Elias Wren | 修订边 6→7 | travel_mode → null，travel_duration → null |
| 14_081 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 19_083 | train | 1 | Edwin Vale | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 16_090 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 18_099 | train | 1 | Edmund Vale | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| sol_06_00 | train | 1 | Edwin Vale | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| sol_06_00 | train | 1 | Edwin Vale | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_09_01 | train | 1 | Matteo | 修订节点 2 | activity_name → measure and draw the central space of the basilica of San Lorenzo |
| sol2_09_00 | train | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| sol2_09_00 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol2_10_02 | train | 1 | Lucia | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_04_05_00 | validation | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_04_06_00 | train | 1 | Marco Vianello | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_05_06_00 | train | 1 | Eleanor Vale | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol_06_08_00 | validation | 1 | Lucia | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol_07_01_00 | train | 1 | Lydia Marsh | 修订节点 5 | activity_name → playing my concertina |
| sol_08_10_00 | train | 1 | Edmund Vale | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| sol_09_07_00 | train | 1 | Edmund Vale | 修订节点 4 | activity_name → brought the dry bedding upstairs |
| sol_09_07_00 | train | 1 | Edmund Vale | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_10_01_00 | train | 1 | Caterina | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol_10_02_00 | train | 1 | Luca | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_10_08_00 | train | 1 | Neri | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel_3_0 | train | 1 | Edwin Vale | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel10_3_0 | train | 1 | Caterina | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel10_5_0 | train | 1 | Elias Reed | 修订节点 4 | activity_name → studied the course of the Severn on a map |
| cancel10_5_0 | train | 1 | Elias Reed | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_2_0 | train | 1 | Caterina | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_2_0 | train | 1 | Caterina | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_3_0 | train | 1 | Livia | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_5_0 | validation | 1 | Nathaniel Reed | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_5_0 | validation | 1 | Nathaniel Reed | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_5_0 | validation | 1 | Nathaniel Reed | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_6_0 | train | 1 | Thomas Vale | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_7_0 | train | 1 | Ada Conti | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_9_0 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_10_0 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_1_1_1 | train | 1 | Neri | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_3_0 | train | 1 | Elias Holt | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_4_0 | validation | 1 | Ada Neri | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_5_0 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_5_0 | train | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_5_0 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_6_0 | train | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_7_0 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_2_7_0 | train | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_1_0 | train | 1 | Ettore Neri | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_2_0 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_3_0 | validation | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_3_0 | validation | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_3_0 | validation | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_4_0 | train | 1 | Matteo | 删除边 3→4 | 换盆后坐在原处休息 |
| cancel30_3_6_0 | validation | 1 | Nathaniel Reed | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_9_0 | train | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_9_0 | train | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_9_0 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_9_0 | train | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| cancel30_3_10_2 | train | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| interleave40_1_1_0 | train | 1 | Caterina | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| interleave40_1_1_0 | train | 2 | Matteo | 修订节点 2 | activity_place → the upper chamber of his house |
| interleave40_1_4_0 | validation | 2 | Mercy Bell | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| interleave40_1_6_0 | train | 1 | Edwin Shaw | 修订节点 2 | activity_place → the front room at his lodging in Hulme |
| interleave40_1_6_0 | train | 2 | Martha Bell | 修订节点 2 | activity_name → repairing the worn hem of her apron |
| interleave40_1_7_0 | validation | 1 | Clara Fenwick | 修订节点 2 | activity_place → the kitchen at her lodging in Hackney |
| interleave40_3_4_0 | train | 2 | Lisabetta Neri | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| interleave40_4_10_0 | train | 1 | Eleanor Venn | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| interleave40_4_10_0 | train | 2 | Matthew Pike | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| H001 | train | 1 | Livia | 修订节点 1 | activity_start_time → null |
| H093 | train | 1 | I | 修订节点 9 | activity_place → the kitchen at my home |
| H093 | train | 1 | I | 修订节点 10 | activity_place → the table at my home |
| H093 | train | 2 | Martha | 修订节点 1 | activity_name → Measure damaged corner with the narrator |
| H093 | train | 2 | Martha | 修订节点 5 | activity_name → Inspect repaired sail with the narrator |
| fiction_097 | test | 1 | Lorenzo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 15_134 | test | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol3_09_00 | test | 1 | Lucia | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_115 | test | 1 | Matteo | 删除边 1→2 | 同一建筑内或附属屋顶的短距离移动 |
| 14_115 | test | 1 | Matteo | 删除边 2→3 | 同一建筑内或附属屋顶的短距离移动 |
| 14_115 | test | 1 | Matteo | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| 14_115 | test | 1 | Matteo | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_06_06_01 | test | 1 | Nicolò | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_05_10_00 | test | 1 | Livia | 删除边 3→4 | 同一建筑内或附属屋顶的短距离移动 |
| sol_05_10_00 | test | 1 | Livia | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
| sol_06_09_00 | test | 1 | Alice Mercer | 删除边 4→5 | 同一建筑内或附属屋顶的短距离移动 |
