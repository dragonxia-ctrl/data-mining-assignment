# 挑战集评测报告（24 题）

> 这 24 题未参与主 60 题的调参，用于检查系统对改写、反解和混合表示的泛化。期望值由 `eval/expected.py` 独立计算。

- 生成时间：2026-10-29T05:56:09+00:00
- 题量：24
- 综合平均分：**1.0000**（严格 100.0%）
- 数值准确率：1.0
- 公式准确率：1.0
- 页码准确率：1.0
- P50 / P95：19.4 / 133.3 ms

## 逐题

| id | 问题 | 期望 | 实际 | 分数 |
|---|---|---|---|---:|
| c001 | 光圈开到 f/4，快门 1/60 秒，EV100 是多少？ | ev100 = 9.906890595608518 EV | answer/ev100 = 9.906890595608518 E | 1.000 |
| c002 | ISO 800 在晴天 f/16 下用多快快门？ | sunny16 = 0.00125 s | answer/sunny16 = 0.00125 s | 1.000 |
| c003 | ND1000 相当于几档减光？ | nd_filter = 9.965784284662087 EV | answer/nd_filter = 9.9657842846620 | 1.000 |
| c004 | 闪光灯 GN=36，离主体 3 米，该用多大光圈？ | flash_guide = 12.0 f-number | answer/flash_guide = 12.0 f-number | 1.000 |
| c005 | GN=36 从 ISO100 提到 ISO200 后是多少？ | gn_iso = 50.91168824543143 m | answer/gn_iso = 50.91168824543143  | 1.000 |
| c006 | 50 mm 镜头在 APS-C 上手持，安全快门大概多少？ | camera_shake = 0.01333333333333333 | answer/camera_shake = 0.0133333333 | 1.000 |
| c007 | 24 mm 全画幅拍星空，500 法则最长曝光？ | astro_500 = 20.833333333333332 s | answer/astro_500 = 20.833333333333 | 1.000 |
| c008 | 35 mm、f/11、c=0.03 mm 的超焦距？ | hyperfocal = 3747.1212121212125 mm | answer/hyperfocal = 3747.121212121 | 1.000 |
| c009 | 全画幅 43.27 mm 对角线，c 取多少？ | coc_diagonal = 0.02884666666666667 | answer/coc_diagonal = 0.0288466666 | 1.000 |
| c010 | 100 mm 镜头对焦 1 m，放大倍率？ | magnification = 0.1111111111111111 | answer/magnification = 0.111111111 | 1.000 |
| c011 | 1:2 微距、f/11，有效光圈？ | macro_aperture = 16.5 f-number | answer/macro_aperture = 16.5 f-num | 1.000 |
| c012 | m=0.5 时皮腔曝光倍率？ | bellows_factor = 2.25 dimensionles | answer/bellows_factor = 2.25 dimen | 1.000 |
| c013 | 36 mm 宽、24 mm 焦距的视场角？ | fov = 73.73979529168804 deg | answer/fov = 73.73979529168804 deg | 1.000 |
| c014 | 50 mm 镜头在 M4/3 上等效焦距？ | crop_focal = 100 mm | answer/crop_focal = 100.0 mm | 1.000 |
| c015 | c=0.029 mm、550 nm 的衍射极限光圈？ | diffraction_limit = 21.60953800298 | answer/diffraction_limit = 21.6095 | 1.000 |
| c016 | EV15 到 EV11 相差几档？ | ev_difference = -4 EV | answer/ev_difference = -4.0 EV | 1.000 |
| c017 | ND8 后从 1/250 s 变成多少？ | nd_time = 0.032 s | answer/nd_time = 0.032 s | 1.000 |
| c018 | EV_ISO=15、ISO=800、N=5.6，快门多少？ | ev100 = 0.007656249999999999 s | answer/ev100 = 0.00765624993769462 | 1.000 |
| c019 | 已知景深总深 2 m、f=35、N=11、c=0.03，求对焦距离 | dof_total = 1731.3395294136626 mm | answer/dof_total = 1731.3395294297 | 1.000 |
| c020 | 已知 GN2=60、GN1=30、ISO1=100，求 ISO2 | gn_iso = 400.0 ISO | answer/gn_iso = 399.9999996930167  | 1.000 |
| c021 | 已知新快门 1/60、原快门 1/250，求曝光补偿 | exposure_compensation = 2.05889368 | answer/exposure_compensation = 2.0 | 1.000 |
| c022 | 已知视场角 60 度、W=36 mm，求焦距 | fov = 31.176914536239792 mm | answer/fov = 31.17691450132832 mm | 1.000 |
| c023 | 已知微距景深 2 mm、N=11、c=0.03，求放大倍率 | macro_dof = 0.7626830263609632 dim | answer/macro_dof = 0.7626830265703 | 1.000 |
| c024 | ND8 加 ND0.9 一共几档？ | nd_stacked_factor = 5.989735285398 | answer/nd_stacked_factor = 5.98973 | 1.000 |

## 失败案例

无。