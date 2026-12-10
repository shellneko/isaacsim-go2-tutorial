# 第2章: Isaac Sim 6.1 の基礎と Go2 スポーン入門

強化学習に入る前に、まず **Isaac Sim 6.1 を Python スクリプト（Standalone モード）から自在に操る基礎知識** を身につけましょう。後の第 5 章（ポリシー導入）や第 6 章（コードによるカメラ・LiDAR 装着）は、すべて本章の概念をベースに動きます。

---

## 1. 初心者向け: Isaac Sim のコア概念（USD / Stage / Prim / World）

Isaac Sim は **OpenUSD（Universal Scene Description）** という Pixar 発祥の 3D シーン記述規格を土台にしています。ロボット開発の観点から、最低限押さえるべき 4 つの用語は次の通りです。

| 用語 | わかりやすい例え | ロボットシミュレーションでの役割 |
| :--- | :--- | :--- |
| **Stage（ステージ）** | 映画のセット全体・3D ワールド | シミュレーション空間そのもの。1 つのシーンに 1 つ存在するツリー構造のルート |
| **Prim（プリム）** | 舞台上のモノ（木・箱・ロボットの部品） | ステージツリー上のすべてのノード（例: `/World/Go2`, `/World/Go2/base`, `/World/DomeLight`） |
| **World（ワールド）** | 物理法則と時間の管理監督 | `physics_dt`（物理計算の刻み幅）と `rendering_dt`（描画の刻み幅）を進め、`reset()` や `step()` を司るクラス |
| **Articulation（アーティキュレーション）** | 関節で繋がったロボット本体 | 複数の剛体リンクと関節（DOF）をまとめて扱う物理対象（例: 12 自由度の Unitree Go2） |

### 1.1 Standalone スクリプトの絶対に守るべきルール

Isaac Sim を Python から単独起動するときは、**`SimulationApp` を他の `omni.*` / `pxr.*` / `isaacsim.core.*` / `isaacsim.sensors.*` より必ず先にインスタンス化する** という鉄則があります。

```python
# 1. 最優先で SimulationApp をインポートして起動する
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

# 2. SimulationApp 起動後に初めて他のモジュールをインポートする
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
```

もし `SimulationApp(...)` より前に `pxr` や `omni.usd` などをインポートしてしまうと、Kit の拡張プラグイン（`omni.usd_config.extension` 等）が初期化される前に C++ バインディングが読み込まれてしまい、`AttributeError` やクラッシュの原因になります。

---

## 2. チュートリアル 1: Hello World — 箱を落としカメラで撮影する

最初の練習スクリプト [`scripts/01_hello_world.py`](./scripts/01_hello_world.py) では、床・照明・自由落下する青い立方体・オレンジの目印球・レンダリング用カメラを Python だけで生成します。

### 2.1 コードの重要ポイント解説

1. **`World` の初期化**:
   ```python
   world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
   world.scene.add_default_ground_plane()
   ```
   メートル単位系で、物理ステップと描画ステップをともに 60 Hz（16.67 ms）に設定しています。
2. **剛体（`DynamicCuboid`）と視覚マーカー（`VisualSphere`）の追加**:
   - `DynamicCuboid` は質量と衝突形状を持つ剛体なので、高さ `1.8 m` に配置してステップを進めると重力で床へ落下します。
   - `VisualSphere` は当たり判定を持たない単なる表示用オブジェクトです。
3. **カメラの配置と画像取得**:
   - `Camera(prim_path="/World/RenderCamera", position=eye, orientation=quat_wxyz, frequency=30, resolution=(1280, 720))` でカメラを作ります。
   - **重要**: `world.reset()` を呼んだ**後**に `render_cam.initialize()` を呼び、`world.step(render=True)` で複数フレーム描画を進めてから `render_cam.get_rgba()` で RGBA 配列を取得します。

### 2.2 実行と出力確認

ヘッドレスモード（GUI ウィンドウなし）で実行してスクリーンショットを生成します。

```bash
mamba activate isaac
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
python 02_isaac_sim_basics/scripts/01_hello_world.py --headless
```

GUI を開いてインタラクティブに確認したい場合は `--headless` を外して実行します：
```bash
python 02_isaac_sim_basics/scripts/01_hello_world.py
```

実行ログでは、`DynamicCuboid` が `z = 1.8 m` から `z = 0.250 m`（一辺 `0.5 m` の立方体の中心高さ＝床に着地）まで落下したことが確認でき、以下の画像が出力されます。

![Hello World シミュレーション結果](./images/hello_world_sim.png)

> [!WARNING]
> **カメラ `frequency` 指定時の落とし穴（Isaac Sim 6.1）**
> Kit のメインループはデフォルト `60 Hz` で動作するため、`Camera(..., frequency=30)`（60 の約数）は通りますが、`frequency=50` のように 60 で割り切れない周波数を指定すると初期化時に例外が発生します。第 5 章・第 6 章のように `200 Hz / 50 Hz` の制御ループと併用する場合は、`frequency` 引数を**省略**するのが安全です。

---

## 3. チュートリアル 2: Unitree Go2 のスポーンと関節制御

次のスクリプト [`scripts/02_spawn_go2.py`](./scripts/02_spawn_go2.py) では、NVIDIA 公式アセットサーバ（初回以降は `/tmp` に自動キャッシュ）から Unitree Go2 の USD モデルを読み込み、関節構造を確認して基本立位（Default Standing Pose）をとらせます。

### 3.1 USD ツリーと 12 自由度（DOF）の構造

Go2 を `/World/Go2` に読み込むと、ステージ上に次のようなリンク階層が作られます。

```text
/World/Go2
├── base              （胴体ルートリンク：IMU、コンピュータ、バッテリ搭載）
├── Head_upper / Head_lower （頭部前面ユニット）
├── FL_hip -> FL_thigh -> FL_calf -> FL_foot   （左前脚：3関節 + 足先）
├── FR_hip -> FR_thigh -> FR_calf -> FR_foot   （右前脚：3関節 + 足先）
├── RL_hip -> RL_thigh -> RL_calf -> RL_foot   （左後脚：3関節 + 足先）
└── RR_hip -> RR_thigh -> RR_calf -> RR_foot   （右後脚：3関節 + 足先）
```

> [!IMPORTANT]
> **第 6 章への伏線（コードによるセンサ装着）**
> カメラや LiDAR を「ロボットと一緒に歩く」ようにコードから取り付けるときは、ワールド原点 `/World/` ではなく **Go2 の胴体 `/World/Go2/base` の子プリム（例: `/World/Go2/base/rgbd_camera`）** として生成します。すると USD の親子関係により、胴体が歩いたり傾いたりしてもセンサが物理的に剛結されて追従します！

### 3.2 PD ゲインとデフォルト関節角の設定

スクリプト内ではまず物理刻みを強化学習・デプロイ時と同じ **`physics_dt = 1/200 s`（200 Hz）、`rendering_dt = 1/50 s`（50 Hz）** に設定し、`SingleArticulation` として Go2 を取得します。

`world.reset()` 後に `go2.dof_names` を出力すると、Go2 には以下の **12 関節** があることが確認できます（並び順にも注目してください）。

1. Hip（股関節の外転・内転）: `FL_hip_joint`, `FR_hip_joint`, `RL_hip_joint`, `RR_hip_joint`
2. Thigh（太もも・前後ピッチ）: `FL_thigh_joint`, `FR_thigh_joint`, `RL_thigh_joint`, `RR_thigh_joint`
3. Calf（すね・膝ピッチ）: `FL_calf_joint`, `FR_calf_joint`, `RL_calf_joint`, `RR_calf_joint`

これらに Isaac Lab の標準設定（`UNITREE_GO2_CFG`）と同じ PD ゲイン（`Kp = 25.0`, `Kd = 0.5`）と目標関節角：
- Hip: 左 `+0.1 rad`, 右 `-0.1 rad`
- Thigh: 前脚 `0.8 rad`, 後脚 `1.0 rad`
- Calf: 全脚 `-1.5 rad`

を `ArticulationAction(joint_positions=default_q)` で 200 物理ステップ（1.0 秒間）与え続けます。

### 3.3 実行結果

```bash
python 02_isaac_sim_basics/scripts/02_spawn_go2.py --headless
```

実行時の実測ログ（抜粋）：
- `Go2 DOF count  : 12`
- `Go2 settled root position: [-0.087, -0.013, 0.286]`

![Unitree Go2 スポーン結果](./images/go2_spawn_sim.png)

まだこの時点では「バランスを取る知能（フィードバック制御）」が入っていないため、単に固定の目標角度を PD 制御しているだけで、少し後ろへ沈み込みつつ（`z = 0.286 m`）立位を保っています。

次の [第3章: Go2 強化学習の理論と報酬設計](../03_rl_theory_and_go2_design/README.md) では、この 12 関節を賢く連動させて「転ばずに・直立姿勢を保って・目標速度通りに歩行と旋回を行う」ポリシーを強化学習でどう作るのか、仕組みと数式を深掘りします。
