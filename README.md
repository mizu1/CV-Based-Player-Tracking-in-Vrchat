# CV-Based Player Tracking in VRChat

VRChat 纯视觉跟随与局部寻路插件。输入是游戏窗口画面。锁定后优先根据人体轨迹与估算深度控制转向和距离。局部地面地图用于选路，三维语义点云用于空间定位和丢失后的方位提示。OCR 提供名字牌上的身份线索。

## 1. 整体架构

```text
游戏画面
├─ BiSeNetV2 → 地面、障碍物与未知区域 → 局部通行网格 → 短步选路
├─ BiSeNetV2 人体分割 + Depth Anything V2 深度 → 人体观测 → 跨帧轨迹 → 转向与距离
├─ 深度 + 静态图像特征 → 相机位姿 → 局部三维语义点云 → 重找方位提示
└─ OCR 名字牌 → 确认身份、绑定人体轨迹、丢失时复核
```

| 组件 | 职责 |
|---|---|
| [人体追踪](src/person_tracking.py) | 根据运动、外观和空间位置关联人体。对齐成功时可利用地图坐标，也支持在相机坐标中跟踪。 |
| [局部通行网格](src/navigation.py) | 从地面分割投影出当前视野中的可走区域。选路用于搜寻和重找时的短步移动。 |
| [三维地图](src/mapping.py) | 将对齐的深度观测融合到当前世界实例的点云，记录目标在地图中的位置，给重找提供方位线索。 |
| [名字牌识别](src/pipeline.py) | 初次按昵称搜索，锁定后定期复核。人体轨迹丢失时，可用当帧确认的名字牌辅助转向。 |
| [跟随控制](src/follower.py) | 消费当前的人体位置和距离估计，控制视角、维持距离，并负责跟丢后的搜索。 |

二维地面网格负责局部选路。三维点云提供空间参照，目前没有在整张三维地图上规划路线。三维位姿未对齐时，相机坐标中的人体观测仍可用于跟随。切换 VRChat 世界实例时会清空地图和已记忆的玩家位置。

## 2. OCR 名字牌子系统

### OCR 选型

| 方案 | 体积 | 多语言 | 坐标输出 | 实时性 | 结论 |
|---|---|---|---|---|---|
| **PP-OCRv6 mobile/small（RapidOCR + ONNX Runtime）** | det 9.5MB / rec 20MB（tiny 档 1.7MB / 4.3MB） | 中/繁/英/日 + 50 余种拉丁语系，韩/俄等走附加模型 | 四点框 + 文本 + 置信度 | GPU ≈ 80ms/帧(1080p)，CPU 亦可 | **本项目采用** |
| EasyOCR（CRAFT + CRNN） | torch 依赖 ≈ 100MB+ | 80+ 语言 | 四点框 | CPU 慢、启动重 | 依赖过重，不选 |
| Tesseract | ≈ 30MB/语言包 | 多语言 | 轴对齐框 | 对游戏描边字、彩色背景鲁棒性差 | 精度不满足，不选 |
| PaddleOCR 原生（paddlepaddle） | 与上相同 | 最全 | 四点框 | 需 paddle 运行时 | Python 3.13 轮子不全，改用其 ONNX 版（RapidOCR） |

关键点：**PP-OCRv6 的 `multi` 检测模型一个模型就能覆盖中/英/日/拉丁**，名字框定位只需要检测框，识别是可选项，因此两阶段设计可以做到"只通信坐标 ≈ 45ms/帧"。

语言覆盖：

- `PP-OCRv6` multi：`ch` `chinese_cht` `en` `japan` + 拉丁语系 40 余种（默认）
- `PP-OCRv5` 附加模型：`korean` `cyrillic` `arabic` `th` `el` `devanagari` `ta` `te` —— 主模型置信度低时**自动二次识别**（懒加载，不占常态开销）

### 名字牌检测与识别流程

```
截屏(mss) ──► 缩放(长边 ≤960) ──► det 检测框 ──► 几何筛选/同行合并
                                                    │
           ┌────────────────────────────────────────┴───────────────┐
           │ det-only：直接输出坐标（最快）                          │
           │ 完整模式：回原分辨率裁剪 → rec 识别（+ 多语言回退）      │
           └────────────────────────────────────────┬───────────────┘
                                                    ▼
                         名字框判定（宽高比/字数/置信度/描边）→ 跟踪 ID → JSON/可视化
```

- **检测在小图上做**：1080p → 960×544，检测耗时降到 1/4，名字框位置精度不受影响（框坐标会按比例还原）。
- **识别在原图上裁剪**：小字（远处玩家 12~20px 高）不会被缩放糊掉。
- **几何预筛在识别前**：一帧里几百个文本框时，只把"像名字"的十几个送去识别，避免帧率雪崩。

### 2.1 五层过滤（`src/filters.py`）

真实画面里 HUD、世界招牌、店招都会同时被识别出来，所以要分五层收敛：

| 层 | 规则 | 生效时机 | 能干掉什么 |
|---|---|---|---|
| 1. HUD 固定区域 | 归一化矩形，框中心落入即丢弃 | 识别前（省算力） | `Esc` `Tab` `R` `Y` `F4` `F5`、准星、动作菜单 |
| 2. 文本规则 | 最短长度 + 正则黑名单 | 识别后 | 单字母/功能键文字 |
| 3. 静止判定 | 相机在动（相位相关测得位移 > 1.2px）却位置+文本连续 6 帧不变 → 判为 HUD | 识别后 | 粘在屏幕上的残留 HUD、字幕类 UI |
| 4. 彩色字形 | 字形像素高饱和占比 > 45% → 判为场景贴图 | 识别后 | 彩色 LOGO / 霓虹招牌（实测 TERE SCOPE 饱和度 127，玩家名 0~13） |
| 5. 背景锁定 | 框位移与背景位移（LK 光流 + 相似变换）差值 < 2.5px 且连续 6 帧 → 判为"焊在世界里" | 识别后 | 世界招牌、路牌、涂鸦 |

第 3、5 层刻意**只在相机移动时生效**：相机不动时玩家名字和世界招牌都不动，此时做运动判定会把站桩玩家一起误杀。

各条规则的有效性是在真实 VRChat 画面上量过之后定的，**单帧外观特征基本无法区分玩家名和世界文字**（实测 `飲酒中` 与 `kanzur` 的宽高比/笔画比/背景方差几乎重合），能用的只有"颜色"和"运动"这两条物理性质。

> 第 5 层的已知误杀场景：玩家贴着与背景同深度的墙站立时，位移与背景一致，会被当招牌剔除。招牌多、玩家少的场景可开；纯跟踪场景若发现有的玩家总是"消失又出现"，把 `background_locked.enabled` 关掉即可。

想弄清某个框为什么被保留/丢弃，用探针工具：

```powershell
python tools/probe_boxes.py     # 打印每个候选框的几何/颜色/笔画特征，并输出裁剪拼图
```

### 2.2 关于名字板外面的"半透明黑底板"

底板看起来是个强特征（圆角矩形 + 彩色描边 + 压暗的背景），但实测**不能当判别依据**：

- 双环亮度差（板内环 vs 板外环）：名字板 -0.39 / 0.18，而墙面 LOGO 0.25、桌牌 0.31 —— 世界文字反而"更像有底板"，因为板外环经常压到家具、人物等更暗的东西。
- Canny 轮廓找圆角矩形：这个尺度下（板高 90~100px）边框只有 2~3px，且多块名牌互相重叠，闭合轮廓提不出来。

底板真正带来的影响是**降低文字对比度**：名字是白色但叠在半透明浅色板上，DB 检测的置信度上不去。所以 `box_thresh` 必须从 0.5 降到 **0.3**，否则整块名牌会被漏检（实测 `Kamu かむ` 在 0.5 时完全不输出，0.3 时稳定检出）。

过滤器自测（不需要模型）：

```powershell
python tests/test_filters.py
```

## 3. 安装

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

GPU 加速（推荐，RTX 显卡）：

```powershell
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu==1.23.2" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> `onnxruntime-gpu` 的 CUDA 版本必须和驱动/已装的 CUDA 对齐：**1.23.x → CUDA 12.x + cuDNN 9**，1.31.x → CUDA 13。若机器上有 PyTorch（`torch/lib` 内含 cuDNN 9 与 CUDA 运行库），本项目的 `src/ocr_engine.py` 会自动把这些目录加入 DLL 搜索路径，无需手动配 PATH。GPU 不可用时会打印提示并自动回退 CPU。

RapidOCR 模型首次运行时自动下载到 `site-packages/rapidocr/models/`（约 30MB）。

BiSeNetV2 和 Depth Anything V2 的 ONNX 文件是本地推理产物。新克隆需要按
[`tools/export_bisenet.py`](tools/export_bisenet.py) 和 [`tools/export_depth.py`](tools/export_depth.py)
重建，或将已有的导出文件放入 `assets/`。

## 4. 使用

```powershell
# 1) 单图验证（最常用）：输出坐标 + 标注图
python tools/ocr_image.py assets/test_scene.png --save out/annotated.png --json out/result.json

# 2) 实时定位 VRChat（窗口需可见/前台，截屏基于桌面 GDI）
python run_realtime.py --window VRChat

# 3) 只定位不识别，最快，输出坐标
python run_realtime.py --window VRChat --det-only --json

# 4) 只关心屏幕某块区域（left,top,width,height），进一步提速
python run_realtime.py --region 400,150,1120,780

# 5) 找不到窗口标题时先列一下
python run_realtime.py --list-windows

# 6) 本机测速（挑模型档位 / det 分辨率）
python tools/bench.py assets/test_scene.png --det-max-side 960

# 7) 按昵称锁定并跟随某个玩家（默认演练，不动角色）
python run_follow.py --name Kamu
python run_follow.py --name Kamu --live        # 真的转视角/走位

# 8) 先侦察：自动走几个点位各转一圈，列出附近谁可以被跟踪
python run_scout.py --osc
```

窗口内快捷键：`q`/`ESC` 退出，`d` 切换显示全部文本框，`s` 保存当前帧截图。

### 输出格式

标准输出每做一次 OCR 打一行 JSON：

```json
{"ts": 1794146267.06, "frame": 28, "count": 1, "motion": 0.4,
 "plates": [{"id": 6, "text": "夜桜みなと", "score": 0.9998,
             "x": 965.0, "y": 101.0, "w": 182.0, "h": 54.0,
             "cx": 1056.0, "cy": 128.0, "hits": 13,
             "vx": 12.5, "vy": -3.1, "speed": 12.9,
             "still": 0, "bg_lock": 0, "tag": "primary"}]}
```

- `x/y/w/h`：名字框左上角与宽高，**屏幕物理像素**（相对采集区域左上角，区域模式时需加上 `region.left/top`）
- `cx/cy`：中心点，做距离/跟踪时更方便
- `id`：轨迹 ID，同一玩家在帧间保持不变；`hits`：该轨迹累计命中帧数
- `vx/vy/speed`：屏幕速度（像素/秒，EMA 平滑），**角色运动的主要信号**
- `motion`：整帧相机位移（相位相关），用于判断当前画面是否在动
- `still/bg_lock`：连续静止帧数 / 连续跟随背景帧数，调试过滤时看这两个值
- `tag`：`primary` 为主动识别模型，`fallback:korean` 等表示走了附加语言模型

### 按昵称跟随（`run_follow.py` / `src/follower.py`）

```python
from src.follower import FollowConfig, TargetFollower

result = follower.run("Kamu")      # 传入昵称
result.ok                          # True = 跟随成功
result.status                      # found / timeout / lost / not_found
```

1. **初次锁定**。先在当前画面找昵称。找不到时扫视，必要时沿语义网格确认的开阔方向短走。HTTP 默认仅在局部搜索，显式启用 `search_route` 后可继续沿预设路线搜索。
2. **持续跟随**。优先使用已绑定的人体轨迹，把人体在画面中的偏移换算成转角，并用人体深度估算维持距离。期间定期 OCR 复核身份。空间模型不可用时，仍可按名字牌轨迹跟随，在没有可靠深度时以名字框高度粗估距离。
3. **短时丢失与重找**。人体丢失后，当帧重新确认的名字牌可以接管转向，恢复人体轨迹后再继续移动。两种线索都缺失时，参考最后视线方向和近期地图方位，在附近搜寻。局部搜索也失败时扩大到整圈扫视，稳定重锁后恢复下一次丢失的重找次数。

安全性：默认 **DRY-RUN**，只识别和打印"打算怎么动"（`moves` 里能看到 `rotate +45°`、`move W 0.60s`），
必须加 `--osc` 或 `--live` 才会真的操作角色；异常/中断一定松键。

### OSC 控制（推荐）

VRChat 里 `Options → OSC → Enabled` 打开后，用 `--osc`（默认端口 9000）驱动，不需要窗口焦点：

```powershell
python run_follow.py --name Kamu --osc                # 走 OSC 真跟随
python run_follow.py --name Kamu --osc --verbose      # 带逐帧遥测
python tools/osc_probe.py                             # 校准转速与转向符号
```

`/input/LookHorizontal` 的实测特性（决定了很多参数为什么这么设）：

| 现象 | 实测 | 影响 |
|---|---|---|
| 小幅值不响应 | `0.19` / `0.50` 都 **0px 位移** | 不能做模拟量微调 |
| 短脉冲被吃掉 | `0.10s` 无效，`0.15s` 起有效 | 单次转角下限 ≈ 29° |
| 满速约 190°/s | 0.2s 脉冲 ≈ 30~38° | `turn_deg_per_sec: 190` |
| 转向符号 | 不同环境测量结果不一致 | 按本机校准设置 `look_sign` |

目标的水平偏角按画面宽度和 FOV 换算。转向和前进共用对准边界，由 `aim_dead_px` 和 `walk_center_px` 中较小的一项决定，并考虑 OSC 最小步进的一半。转头后用下一帧重新确认方向，再决定是否迈步。

实测一次完整跟随（1920×1080、房间内 1 名目标）：

```
[lock] 搜索中找到：poipoisiophina (#1)
scan 12: #1 'poipoisiophina' cx=1104 err=+144px h=34 依据=id
...
[跟随成功] 65 次扫描 / 20.9s，ID 全程不变，误差收敛到 144px（死区内）
```

### 跟随是"一直跟"还是"跟一会儿"

默认 `follow_seconds: 600`——**跟 600 秒就退出**（`status=timeout`，`ok=True`）。要一直跟：

```powershell
python run_follow.py --name Kamu --osc --forever    # 一直跟，直到 F10 / Ctrl+C
python run_follow.py --name Kamu --osc --follow-seconds 300
```

“到地方就不跟”是另一回事：当目标处于合适距离且水平误差在死区内时，
程序会站定保持，不再贴上去；但它仍在持续扫描、保持轨迹 ID，一有变化立刻继续跟。

**单线程就够**：跟随循环本身是串行的（截图 → 检测 → 一个动作 → 等下一帧），
节奏由 OCR 决定，多线程只会引入状态竞争。真正需要"异步"的只有两件事：

| 机制 | 实现 | 说明 |
|---|---|---|
| 急停 | 每帧轮询 `GetAsyncKeyState(F10)`（约 1µs，无锁） | 比开线程简单，也不会有退出时线程卡住的问题 |
| OSC 归零看门狗 | `OscInputController` 内一个 daemon 线程 | 只负责"程序异常退出时把 `/input/*` 归零"，防止角色一直往前走 |

如果以后要边跟边做别的事（录像、统计、同时跑侦察），再把跟随循环搬到线程里。

### 侦察：附近有谁能跟（`run_scout.py` / `src/scout.py`）

不确定该跟谁时先跑侦察：程序按 `scout.route` 走到若干点位，每个点位转一圈，
把看到的名字汇总成候选名单，按"出现在几个点位"排序（跨点位越多越可信）。

```
==== 调查结果 ====
扫描 18 次 / 3 个点位 / 用时 20.6s
共 4 个候选，其中 3 个可跟踪（出现≥2次）
   1. abnormal@jp        框高   51px  出现  5 次 / 3 个点位  id=#4  朝向  0°  [可跟踪]
   2. Shipping           框高   54px  出现  2 次 / 2 个点位  id=#1  朝向  0°  [可跟踪]
   3. sanhualimi23       框高   42px  出现  2 次 / 2 个点位  id=#3  朝向180°  [可跟踪]
   4. んです              框高   25px  出现  1 次 / 1 个点位  id=#6  朝向 45°  [仅一次] 单点少量(可能路过)

建议跟这位（多点确认最稳）：python run_follow.py --name abnormal@jp --osc
```

汇总规则：

| 情况 | 处理 |
|---|---|
| 同名在不同点位出现 | 合并成一个候选，`points` 越多越可信 |
| 一块名字板被切成两段（`poipoisiophir` + `ina`） | 同一次扫描、同行、横向相邻 → 按位置合并 |
| 墙上海报/招牌（字很大、只在一个朝向出现） | 排序时排到后面，并标 `大字号(疑似场景文字)` |
| 只被看到一次 | 标 `仅一次`，不算可跟踪 |

注意：侦察只做观测，不跟随。拿到名字后再用 `run_follow.py` 去跟；
如果名单里混进了海报文字（例如 `VRMarketplace`），直接忽略即可——它不会在多个点位重复出现。

### 跟随侧的稳定性设计

- **经过短遮挡或转头**。使用近期人体位置、运动和外观关联轨迹。三维对齐时可用地图坐标，只有画面观测时用相机坐标。候选难以区分时暂缓关联。
- **OCR 漏检或恢复**。已绑定的人体可以跨帧继续跟随。人体丢失时，只有当帧确认的目标昵称能作为转向回退。
- **窗口失焦**。启动时尝试切前台，执行时校验游戏窗口，失焦中止并松键。

名字牌轨迹和人体轨迹是两套 ID。前者通过框重叠和位置预测匹配，后者通过人体观测做时序关联。OCR 和人体可重新绑定，新观测的轨迹 ID 也可能改变。

## 5. 名字牌 OCR 实测性能（i5-12450H + RTX 4060 Laptop，1920×1080）

合成场景（6 个清晰名字板，`det_max_side=960`）：

| 模式 | 设备 | det | rec | 端到端 |
|---|---|---|---|---|
| 检测 + 识别 | CUDA | 44ms | 19ms | **79ms ≈ 12.6 fps** |
| 仅检测（只出坐标） | CUDA | ~45ms | — | **~45ms ≈ 22 fps** |
| 检测 + 识别 | CPU（本机沙箱受限） | — | — | 数秒级 |

真实 VRChat 画面（夜景世界，名字板 13~20px 高，`det_max_side=1536`）：

| 模式 | 端到端 | 帧率 |
|---|---|---|
| 仅检测（只出坐标） | 116ms | **4.9 fps** |
| 检测 + 识别（带昵称文本） | ~350ms | **~2.8 fps** |

明亮室内场景（名字板 ~40px 高、房间内只有 2 个玩家）：

| 模式 | 端到端 | 帧率 |
|---|---|---|
| 检测 + 识别 | 124ms | **3.4 fps** |

> 结论：名字板越小越吃检测分辨率，**VRChat 场景把 `det_max_side` 提到 1536 才稳**（960 只能抓到最近的 1 个）。
> 只做跟踪时用 `--det-only`，帧率翻 3~4 倍；需要昵称文本时再用 `--stride 2` 隔帧识别。

> 上表 CPU 一栏在该测试环境被限流，不代表普通桌面 CPU 表现；正常 8 核 CPU 上 det+rec 约 250~400ms/帧。可用 `tools/bench.py --cuda false` 在自己机器上实测。
> 实际使用建议：VRChat 里名字板通常只有几个，先跑 `--det-only` 拿坐标，需要昵称文本时再开识别，并用 `--stride 2` 隔帧识别。

## 6. 针对 VRChat 的调参

`config.yaml` 主要可调项：

| 配置 | 说明 |
|---|---|
| `ocr.det_max_side` | 检测输入长边。默认 1280；VRChat 真实场景实测 **1536** 才能稳定抓到 15px 左右的名字板，1920 更全但更慢（也可用 `--det-max-side` 临时覆盖） |
| `ocr.box_thresh` | 检测框置信度阈值。**名字叠在半透明底板上时用 0.3**（0.5 会整块漏检），代价是可能多出少量误检 |
| `ocr.det_model_type` | `tiny` 1.7MB 最快但小字弱；`small` 默认；`medium` 最准最慢 |
| `ocr.rec_model_type` | `tiny` 4.3MB，适合只关心坐标 + 粗略文本 |
| `ocr.fallback_langs` | 低置信度时加试的语言模型；只要中日英可设为 `[]` 省掉二次推理 |
| `nameplate.min_height` | 名字框最小高度（像素）。远处玩家名字约 12~16px；UI 文本常更小，调大可过滤 |
| `nameplate.require_outline` | 打开后要求"亮字 + 深色描边"，能显著过滤 VRChat 菜单/名牌 UI 文本，但自定义深色名字会漏 |
| `nameplate.max_chars` | 名字最长字符数，VRChat 昵称上限 16，可设 20 左右排除长句 UI |
| `nameplate.min_hits` | 轨迹命中几帧才输出。1 = 最快但碎片多，2~3 更干净 |
| `nameplate.exclude_zones` | HUD 固定区域（归一化）。名字板被 HUD 挡住时就把对应区域调小 |
| `nameplate.roi` | 只看画面中央，如 `[0.10, 0.28, 0.96, 0.92]`；命令行 `--roi 0.1,0.28,0.96,0.92` 可临时覆盖 |
| `nameplate.drop_text_patterns` | 文本正则黑名单，用于过滤本世界特有的固定 UI 文案 |
| `nameplate.static_ui.motion_threshold` | 相机位移阈值。实测静止时 0.0~0.6px、转身时远大于此值，1.2 比较稳 |
| `nameplate.static_ui.still_frames` | 连续多少帧纹丝不动判为 HUD（帧率越低越要调大） |
| `nameplate.color.max_sat_ratio` | 彩色字形判定阈值。按昵称跟随时，完整匹配的目标可以通过颜色筛选，仍需满足识别置信度和轨迹命中要求 |
| `nameplate.background_locked.frames` | 连续多少帧"跟着背景动"才判为招牌。帧率 3fps 时 6 帧 ≈ 2 秒 |
| `nameplate.background_locked.tolerance` | 位移容差，越小越严格；抖动大的场景可放宽到 4~5px |
| `runtime.stride` | 每 N 帧做一次 OCR，其余帧沿用上一帧结果（跟踪 ID 不丢） |

实用建议：
1. 先用 `tools/ocr_image.py` 在**真实游戏截图**上调 `nameplate.*`，确认没有误检再上实时。
2. 名字板离屏边缘时会被裁断，`--region` 比整屏更稳且更快。
3. VRChat 全屏独占会截不到画面，用 Borderless/窗口模式。
4. HUD 已被 `exclude_zones` 清掉；世界招牌（店名/涂鸦）不是屏幕锚定的，静止判定管不到它，只能靠 `roi` 收窄或把该世界特有的文案加进 `drop_text_patterns`。
5. 被前景名字板/道具遮挡的名字（文字被盖住一半）检测不出来，这是检模型的下限；需要时提高 `det_max_side` 或等遮挡消失。

## 7. 目录结构

```
config.yaml              全部可调参数
run_realtime.py          实时入口（截屏 → OCR → 名字框 → JSON/可视化）
run_server.py            HTTP 服务入口（给 AI agent 调用；下面第 9 节）
src/ocr_engine.py        PP-OCRv6 ONNX 封装：检测/识别/多语言回退/CUDA 自适应
src/capture.py           截屏（整屏/区域/跟随窗口）+ 窗口枚举
src/nameplate.py         名字框几何筛选、同行合并、描边校验、轨迹跟踪
src/filters.py           HUD 区域 / ROI / 文本规则 / 相机位移（相位相关）
src/pipeline.py          截屏→检测→筛选→识别→名字框 的可复用管线
src/follower.py          人体轨迹优先的跟随控制、短步重找与扫视
src/person_tracking.py   根据人体深度、运动和外观做时序关联
src/navigation.py       BiSeNetV2 地面分割、局部网格投影和转向选路
src/mapping.py          深度点云、视角对齐与玩家位置估算
tools/export_bisenet.py  从固定版本的 ADE20K 权重重建 ONNX 文件
tools/export_depth.py   从固定版本的 Depth Anything V2 室内权重重建 ONNX 文件
src/scout.py             侦察：多点位扫视并汇总可跟踪名单
src/control.py           Win32 鼠标/键盘注入（默认关闭，需 --live）；另含急停键轮询
src/osc_control.py       OSC 输入通道（/input/* 数字脉冲）+ 异常归零看门狗
src/server.py            HTTP 服务：能力清单 / 定位 / 跟随 / 侦察 / 急停（标准库实现，零新依赖）
src/vis.py               带中日韩字体的可视化
tools/ocr_image.py       单图验证与调参
tools/bench.py           本机速度基准
tools/osc_probe.py       OSC 转向校准（转速与符号）
tools/make_test_image.py 生成模拟 VRChat 场景测试图
tools/show_image.py      用窗口显示图片，模拟游戏画面
tools/demo_live.py       窗口捕获 + 实时定位单进程自测
tests/test_filters.py    过滤层自测（不依赖模型）
tests/test_follow.py     跟随器自测（昵称匹配 / 身份优先级）
tests/test_scout.py      侦察汇总自测（合并 / 排序 / 标记）
assets/test_scene.png    测试场景（中日英韩俄 6 个名字板）
```

## 8. 给 AI agent 的 HTTP 服务（`run_server.py` / `src/server.py`）

把"定位 / 跟随 / 侦察 / 急停"封装成供外部 agent 调用的 HTTP 接口。标准库实现，无额外依赖。

```powershell
python run_server.py                    # http://127.0.0.1:8765 ，OSC 控制 9000
python run_server.py --no-osc           # 只看不动（不能跟，但能 /locate /scout）
python run_server.py --port 9001 --osc 9000
```

启动后先 `GET /` 拿能力清单（每个接口的用途、参数、返回字段都写在响应里，agent 一次就懂）。
长任务（follow / scout）在后台线程跑，`wait=true` 时 HTTP 最多等 `timeout` 秒，超时返回 `task_id`，
再用 `GET /status?task_id=...` 轮询。`wait=false` 会立即返回 `HTTP 202`、`ok:true` 和 `task_id`。
`ok:true` 表示已提交，最终结果在状态响应的 `result` 中。跟随任务会显示 `searching`、`following` 或 `reacquiring`。
HTTP `/follow` 首次在当前画面查找，再原地扫视。如果扫空，BiSeNet 会比较各方向的通道，优先沿最开阔的一条短步探索，再从新位置扫一圈。每次前进都重新确认地面。显式传 `search_route:true` 可以继续执行预设路线。`GET /status?recent=5` 可复盘最近任务。跟随结果里的 `exact_name_reads` 和 `exact_nameplates` 分别统计 OCR 读到完整目标昵称和最终确认名字框的次数。

人物跟踪会给分割得到的每个人一个临时 ID。可对齐时用三维位置、速度和外观关联相邻帧；暂时失去相机位姿时用补偿镜头转动的画面位置和外观延续。OCR 负责把目标昵称绑定到人物，并在稳定跟随时定期复核。多个匹配相近或人物合并成一块时，等待新的身份线索。任务的 `body_tracking_frames` 记录由人物轨迹驱动的帧数，`/map3d` 的 `tracks` 可查看近期位置和速度。

HTTP 跟随任务可以自动录制调试回放，配置见 `recording`。默认约 4 FPS，单次最多 10 分钟，输出到 `out/traces/<task_id>/`。

- `view.mp4` 显示 448×252 第一视角、人物 ID 和相机对齐状态。
- `model.mp4` 同步显示 BiSeNet 像素分割、相机深度热图和融合后的三维语义世界。热图固定显示 0.3–18 米的估算深度。人物保持独立轨迹，天空和人物不写入静态点云。
- `model.zip` 保存无损类别掩码、逐帧 16 位深度 PNG 和各版本点云。深度 PNG 的像素值是相机前向估算距离的毫米数，0 表示无效。`manifest.json` 说明类别 ID 与坐标格式。`world.ply` 保存结束时的完整语义点云，可以用三维查看工具旋转、缩放。
- `timeline.jsonl` 按视频帧号串联录像、实际拍摄时间、相机位姿、人物坐标和模型文件。如果没有同帧结果，回放会标注，只在同一地图内保留上次已知世界作为参考。`summary.json` 保存任务结果。

从 `/status?task_id=...` 的 `recording` 可以读取文件路径和就绪状态。实时 `/map3d` 的 `point_classes` 与 `points_xyz_rgb` 顺序相同。`/map3d.ply?color=semantic` 导出实时语义点云。视频播放使用固定帧率，精确时间以逐帧记录为准。

### 关键约定

- **跟随成功 / 找不到**，统一用固定话术，便于 agent 解析：

  | 情况 | `ok` | `status` | `message` |
  |---|---|---|---|
  | 跟上了（到时仍在视野内） | `true` | `timeout` | `跟随成功` |
  | 搜索完仍找不到 | `false` | `not_found` | `找不到目标` |
  | 跟丢且重搜失败 | `false` | `lost` | `找不到目标` |
  | 你按 F10 / `/stop` | `false` | `aborted` | `已停止` |
  | 窗口失焦等异常 | `false` | `error` | 见 `message` |

- 同一时刻只允许一个任务（截图/识别/控制共用一套硬件资源）。占用中再下发任务返回 **409**。
- `POST /stop` 取消当前任务并立即归零 OSC。任务从执行循环退出后，`/status` 会显示 `aborted`。空闲急停不会取消下一次任务。

### 接口一览

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/` | 能力清单与参数说明（不产生动作） |
| GET | `/health` | 设备 / 区域 / 控制通道 / 是否忙碌 |
| POST | `/locate` | 看一眼当前画面，返回所有名字框（不移动） |
| POST | `/follow` | 按昵称锁定并跟随（见上表话术） |
| POST | `/scout` | 走几个点位各转一圈，列出可跟踪的人 |
| POST | `/look` | 手动转视角（度），用于自己找角度 |
| POST | `/move` | 手动走一步（按键 + 秒数） |
| POST | `/stop` | 急停并松键 |
| GET | `/status?task_id=...` | 指定任务的状态与结果，省略 ID 时查询最近的任务 |
| GET | `/navigation` | 最近一次 BiSeNet 投影的局部地图、候选方向和推理状态 |
| GET | `/map3d?points=2500` | 三维点云、相机位姿、玩家位置估算和对齐状态 |
| GET | `/map3d.ply` | 导出带颜色的点云和黄色玩家标记 |
| POST | `/map3d/reset` | 清空本次三维地图，下一帧作为新原点 |

示例：

```powershell
# agent 先看能力清单
curl http://127.0.0.1:8765/

# 先侦察附近有谁（返回可跟踪名单，按跨点位次数排序）
curl -X POST http://127.0.0.1:8765/scout -H "Content-Type: application/json" -d '{"points":3,"sweep_steps":8}'

# 跟其中一个
curl -X POST http://127.0.0.1:8765/follow -H "Content-Type: application/json" -d '{"name":"Antimoniker"}'
# => {"ok":true,"status":"timeout","message":"跟随成功","matched_text":"Antimoniker","id":15,"box":[...],"elapsed":21.3,"scans":65}

# 跟不到（没人 / 名字不在视野）
curl -X POST http://127.0.0.1:8765/follow -H "Content-Type: application/json" -d '{"name":"不存在的人"}'
# => {"ok":false,"status":"not_found","message":"找不到目标","hint":"可以用 /scout 看看附近有谁..."}
```

## 局部地面地图

运行时用 `assets/bisenetv2-ade20k.onnx`，应用侧只依赖现有 ONNX Runtime。模型准备好时使用语义结果选路。模型关闭或加载失败时，沿用原来的边缘判定。正常加载后遇到低置信度观测，就留在原地搜寻。`/health` 会报告实际执行设备和载入错误。

`/navigation` 的 `rows` 从近到远记录当前相机看到的局部网格，左到右对应横向坐标。`1` 表示两帧都支持的地面，`2` 表示有遮挡，`0` 表示未知。选路只经过与近处相连、有足够余量的地面。坐标和通行距离以相机高度为单位，假设地面平坦。只有俯仰与 `navigation.horizon_y` 对得上时，投影才适合做局部避障。

二维通行网格随视角重建。楼梯、落差和玻璃可能被看错。模型权重来自 [CoinCheung/BiSeNet 的 ADE20K 发布](https://github.com/CoinCheung/BiSeNet/releases/tag/0.1.0)，源码许可见 `assets/bisenetv2-LICENSE.txt`。需要重建模型时，用装有 PyTorch 和 ONNX 的 Python 运行 `python tools/export_bisenet.py`。

## 三维点云和玩家位置

后台用 [Depth Anything V2 室内模型](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) 预测深度，再用静态图像特征估算相机位姿。只有对齐成功的画面才合入同一个局部点云。BiSeNet 的人物掩码会从场景点云中剔除角色，并与昵称下方的人物像素配对，估算角色身体中心。近期地图方位与画面预测接近时，可辅助丢失后的第一次转向。

`/map3d` 的 `people` 是已对齐的玩家位置。`latest_camera_people` 是最近一帧的相机相对估算，在当前画面对齐失败时仍可能有结果。`camera_to_map` 是最近一次成功对齐的变换，`latest_aligned` 说明最新一帧是否进入地图。点云以首帧相机为原点，右为 X，下为 Y，前为 Z，距离为模型估算值。人物位置保留 60 秒，地图存在服务内存中，点云导出为 PLY。

三维地图跟随当前 VRChat 实例。开始跳世界、离开实例或换房间时，程序依据本地客户端日志清空点云、相机位姿和玩家坐标，等新实例加载完成后再建图。回到曾访问的实例也从新的相机位置建图。`world` 字段显示当前世界名称、公开世界 ID 和状态（`active`、`loading`、`unknown` 或 `disabled`）。日志不可用时暂停建图和地图方位提示。默认读取 `%USERPROFILE%\AppData\LocalLow\VRChat\VRChat` 下的日志，可通过 `mapping.vrchat_log_dir` 指定目录。重定位失败时也可以手动重置。

`full_sweeps` 统计完整下发 360° 的圈数。旋转角来自控制指令估算，短预算或急停会在圈未完成时退出。三维地图属于局部重建，低纹理场景和转场可能失去对齐，累计位置也可能漂移。

## 已知限制

- 截屏基于桌面 GDI（mss），窗口必须可见；独占全屏 / 被其它窗口遮挡时会截错画面。需要极低延迟可换 DXGI（`dxcam`），但会提高对显卡驱动的耦合。
- 检测在缩放图上做，1080p 下高度 < 10px 的极远名字会漏；需要时提高 `det_max_side` 或用 `tiny`→`small` 模型。
- 韩语/俄语靠回退模型，字体风格化严重时会有个别字符错认（不影响框位置）。
- 名字框位置来自文本检测框，不等同 VRChat 名字板的完整底板区域；需要底板范围可按 `nameplate` 框向外扩固定比例。
