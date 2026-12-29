# 桌面版海岸生物建模

新增的 18 类生物用于环境布景。模型按实物特征做了风格化处理，保留场景原有的显示尺度和生态分区，比例不适合作为物种测量或分布资料。纹理和网格均由代码生成。

## 参考形态

| 对象 | 近景特征 | 参考资料 |
| --- | --- | --- |
| 弹涂鱼 | 高眼位、支撑胸鳍、前后两片背鳍和蓝斑 | [BBC 蓝斑弹涂鱼](https://www.bbc.co.uk/programmes/articles/3TR342j69c9QBypF4s0xwdm/great-blue-spotted-mudskipper) |
| 梭子蟹类、鲎 | 蓝蟹的侧齿、钳和桨状后足，鲎的头胸甲、腹甲和尾剑 | 切萨皮克湾计划的[蓝蟹](https://www.chesapeakebay.net/discover/field-guide/entry/blue-crab)与[鲎](https://www.chesapeakebay.net/discover/field-guide/entry/horseshoe-crab) |
| 藤壶、贻贝 | 成群附着的锥形壳板、顶端开口和双瓣壳的生长纹 | 蒙特雷湾水族馆的[藤壶](https://www.montereybayaquarium.org/animals-the-ocean/animals-a-to-z/acorn-barnacle)与[贻贝](https://www.montereybayaquarium.org/animals-the-ocean/animals-a-to-z/california-mussel) |
| 海星、海葵、潮间带绿藻 | 连续五腕体表、环状触手和褶皱叶缘 | [蒙特雷湾水族馆岩岸生物图鉴](https://www.montereybayaquarium.org/globalassets/mba/pdf/education/activities/critter-cards/aquarium-crittercards-rocky-shore.pdf) |
| 鳗草、大型褐藻 | 带状叶、固着器、藻柄、气囊和波状叶片 | [鳗草](https://www.chesapeakebay.net/discover/field-guide/entry/eelgrass)、[海藻林](https://www.montereybayaquarium.org/animals-the-ocean/ecosystems/kelp-forest) |
| 比目鱼 | 双眼同侧、贴底体形、边鳍和沙地斑纹 | [蒙特雷湾水族馆比目鱼](https://www.montereybayaquarium.org/wallpaper/flatfish-wallpaper) |
| 鱿鱼、虾 | 鱿鱼的外套膜、侧鳍、短腕和长触腕，虾的腹节、触须、腹肢和尾扇 | [NOAA 长鳍鱿鱼](https://www.fisheries.noaa.gov/species/longfin-squid)、[MBARI 深海虾](https://www.mbari.org/news/zombie-shrimp-play-dead-to-avoid-being-eaten/) |
| 灯笼鱼 | 大眼、尾柄与沿腹侧分布的发光器 | [澳大利亚博物馆灯笼鱼](https://australian.museum/learn/animals/fishes/barnards-lanternfish-symbolophorus-barnardi/) |
| 鮟鱇、深海龙鱼 | 鮟鱇的口腔、长牙和头顶诱饵，龙鱼的长躯干、下颌须和侧腹光点 | [蒙特雷湾水族馆黑角鮟鱇](https://www.montereybayaquarium.org/animals-the-ocean/animals-a-to-z/black-seadevil-anglerfish)、[MBARI 龙鱼](https://www.mbari.org/animal/dragonfish/) |
| 海胆、海参 | 密集放射棘、背部疣足和口周触手 | [紫海胆](https://www.montereybayaquarium.org/animals-the-ocean/animals-a-to-z/purple-sea-urchin)、[疣参](https://www.montereybayaquarium.org/animals-the-ocean/animals-a-to-z/warty-sea-cucumber) |

## 代码入口

- `stellar/coastal_habitats.py` 将布景类型映射到建模函数，缓存每类的三档网格。
- `stellar/habitat_geometry.py` 提供截面放样、曲面鳍、眼球和变径管。具体形态分别在 `habitat_fish.py`、`habitat_invertebrates.py`、`habitat_benthos.py`。
- `Surface` 和 `shaders/desktop_world.wgsl` 的 `eval_habitat` 共用材质编号。每个面片的 U 坐标在同一个编号区间内，以便按颜色合批后仍能区分眼、鳍、皮肤和甲壳。
- `stellar/desktop_renderer.py` 的 `_habitat_matrix` 根据局部坡度调整底栖动物朝向。静止动物的各颜色部件共用同一个摄像机遮挡组。
- 数字键 `3` 调整细分上限。近处可在 L2 查看最高精度，远处自动减少截面和次要结构的采样。数字键 `7` 可循环到浅海、中层与深海观察点。
- 在项目目录执行 `python -m unittest tests.test_habitat_models` 可检查网格、尺寸、发光器位置和海床贴合。
