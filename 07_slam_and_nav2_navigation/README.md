# 第7章: SLAM Toolbox + Nav2 による自律ナビゲーションの仕組みと実践

この最終章では、第6章までで構築した「強化学習ポリシー＋コードマウント RGB-D カメラ＆360° RTX LiDAR＋ROS 2 Jazzy ブリッジ」を搭載した Unitree Go2 に対し、**SLAM Toolbox（地図作成と自己位置補正）** と **Nav2（経路計画・追従制御・障害物回避）** を組み合わせて、**未知の仕切り部屋アリーナを自律的に横断してゴールへ到達する** までの仕組みと実践手順を解説します。

---

## 1. この章のファイル構成

```text
07_slam_and_nav2_navigation/
├── README.md
├── config/
│   ├── slam_toolbox_params.yaml     # Ceres ポーズグラフ最適化 + スキャンマッチング設定
│   ├── nav2_params.yaml             # コストマップ・NavfnPlanner・RegulatedPurePursuit・安全監視設定
│   └── go2_nav.rviz                 # 2D 地図・Global/Local Plan・点群・RGB-D・TF 可視化設定
├── images/
│   ├── slam_nav2_pipeline.png       # SLAM Toolbox + Nav2 + Isaac Sim 全体データフロー図
│   ├── go2_navigating_arena_sim.png # 実際に仕切り壁の出入口を通過中の Go2（Isaac Sim 6.1）
│   └── slam_map_and_nav2_path.png   # 構築された占有格子地図と自律走行軌跡（実測）
├── launch/
│   └── go2_slam_nav2.launch.py      # slam_toolbox + nav2_bringup + (任意) RViz2 一括起動
└── scripts/
    └── send_nav_goal.py             # NavigateToPose アクション送信＆地図・軌跡プロット保存
```

---

## 2. SLAM Toolbox + Nav2 全体パイプライン

![SLAM Toolbox + Nav2 パイプライン](images/slam_nav2_pipeline.png)

移動ロボットが未知の部屋を自律走行するには、大きく分けて **「今どこにいて周りがどうなっているかを知る技術（SLAM）」** と **「目的地までぶつからず歩く計画と制御（Nav2）」** の 2 つが協調して働く必要があります。

---

## 3. SLAM Toolbox の技術的仕組み

### 3.1 オドメトリだけではダメな理由（累積誤差と `map -> odom`）
Isaac Sim の `/odom`（現実世界では車輪エンコーダや脚式キネマティクス＋IMU 推定）は滑らかで高頻度（50 Hz）ですが、長距離を歩くと少しずつズレが蓄積（ドリフト）します。  
そこで ROS 2 の標準座標系（REP-105）では、次の 2 段階の変換を用います：

$$\text{map} \xrightarrow{\text{SLAM Toolbox (低頻度・大域補正)}} \text{odom} \xrightarrow{\text{Isaac Sim / ロボット自己位置 (50 Hz 連続)}} \text{base\_link}$$

SLAM Toolbox は `/scan`（現在の LiDAR 点群）と過去の地図を照合することでドリフト量を推定し、**`map -> odom`** の TF を配信して地図座標上の位置を常に正しく保ちます。

### 3.2 ポーズグラフ SLAM（Graph-Based SLAM）の 3 ステップ
本チュートリアルでは `slam_toolbox` の **`online_async`** モード（設定ファイル `config/slam_toolbox_params.yaml`）を使用します。内部では以下の 3 処理が動いています：

1. **フロントエンド: スキャンマッチング (`use_scan_matching: true`)**  
   一定距離（`minimum_travel_distance: 0.25 m`）または角度（`minimum_travel_heading: 0.25 rad`）進むごとに新しいスキャンノードを追加し、相関探索空間（`correlation_search_space_dimension: 0.5 m`, 解像度 `0.01 m`）で直前の複数スキャンと最も一致する姿勢を高速に推定します。
2. **ループクロージャ検出 (`do_loop_closing: true`)**  
   以前通った場所の近く（`loop_search_maximum_distance: 3.0 m`）へ戻ってきた際、過去ノードとの一致度（`loop_match_minimum_response_fine: 0.45`）が高ければ「同じ場所に戻った」という拘束エッジ（ループ閉合制約）をグラフに追加します。
3. **バックエンド: Ceres Solver による非線形最適化**  
   全ノードの位置と相対エッジ誤差の二乗和を **`CeresSolver`（`SPARSE_NORMAL_CHOLESKY` ＋ `LEVENBERG_MARQUARDT`）** で一括最適化し、歪みのない **占有格子地図 `/map`（`OccupancyGrid`, 解像度 `0.05 m/pixel`）** を生成します（Unknown `-1` / Free `0` / Occupied `100`）。

---

## 4. Nav2（Navigation2）の技術的仕組み

Nav2 は ROS 2 のライフサイクルノード群で構成される自律移動フレームワークです。`config/nav2_params.yaml` に設定した各コンポーネントの役割は以下の通りです。

### 4.1 2 層のコストマップ（Global Costmap / Local Costmap）と膨張（Inflation）
- **ロボットフットプリント**: Go2 の実寸法を安全マージン込みで長方形 `[[0.36, 0.18], [0.36, -0.18], [-0.36, -0.18], [-0.36, 0.18]]`（全長 `0.72 m` × 全幅 `0.36 m`）として登録します。
- **Global Costmap（全体地図）**: `static_layer`（SLAM の `/map`）＋ `obstacle_layer`（`/scan`）＋ `inflation_layer`（`inflation_radius: 0.30 m`）で構成され、大域経路計画に使われます。
- **Local Costmap（ロボット周辺 `5 m × 5 m`）**: 5 Hz で更新され、直近の障害物を避ける局所追従に使われます。
- **Inflation Layer（膨張コスト）**: 壁や柱からロボット半径分だけコストを滑らかに広げ、中心点だけを計画してもロボットの肩や足先が壁に擦れないようにします。

### 4.2 経路計画（Planner Server）と脚式ロボット向けの設計知見
`planner_server` には **`nav2_navfn_planner::NavfnPlanner`** を使用しています。ここで、実際に動かして判明した非常に重要な設定ポイントが 2 つあります：

1. **未探索領域を通る際の `NavfnPlanner` 設計 (`use_astar: false` & `track_unknown_space: false`)**:  
   未知の部屋へ向かう際、1° 刻みの LiDAR 遠方部分では未観測セル（`-1`）が細い縞状に残ります。`global_costmap` で `track_unknown_space: true` かつ `use_astar: true` にしていると、Navfn のポテンシャル勾配計算が未探索ポケット境界で破綻（`Failed to create a plan from potential`）して立ち往生する現象が確認されました。そこで **Dijkstra 探索（`use_astar: false`）** と **`track_unknown_space: false`** を組み合わせることで、未知部屋への大域経路も毎秒確実に生成できるようにしています。
2. **経路追従コントローラ（Controller Server）の選定: MPPI から Regulated Pure Pursuit へ**:  
   当初、サンプリング最適制御である **MPPI Controller**（Omni および DiffDrive 設定）でも検証を行いましたが、四足歩行 RL ポリシーは車輪ロボットと異なり **`(vx=0.02, vy=0.03, wz=0.02)` のような極小速度指令では足がほとんど進まない（実測 `0.001 rad/s`）** 特性があります。壁の手前（`x = -0.13, y = -1.19`）で前方衝突コストと前進選好が拮抗した際に MPPI の加重平均速度がデッドバンドに落ちて停止する事象が見られました。  
   そこで、本チュートリアルでは **`nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`** を採用しています：
   - **`use_rotate_to_heading: true` (`rotate_to_heading_angular_vel: 0.65`)**: 出発時や大角度転換時にまず目標経路方向へ確実にその場旋回する（Go2 単体実測 `0.269 rad/s` で安定回転）。
   - **動的ルックアヘッド (`lookahead_dist: 0.8`, 速度比例 `0.45..1.2 m`)**: 経路先の目標点（Carrot）を追いかけるため、2.8 m の出入口の中央を滑らかに狙える。
   - **最低保証速度 (`regulated_linear_scaling_min_speed: 0.22 m/s`)**: 障害物近傍や急カーブで減速しても RL ポリシーが確実に足を踏み出す速度域を下回らず、壁手前での立ち往生がゼロになる。

### 4.3 安全パイプライン（Velocity Smoother & Collision Monitor）と Behavior Tree
`controller_server` が出力した速度指令は以下の安全段を通って第6章の Isaac Sim ブリッジへ届きます：

$$\text{/cmd\_vel\_nav} \xrightarrow{\text{velocity\_smoother (20 Hz)}} \text{/cmd\_vel\_smoothed} \xrightarrow{\text{collision\_monitor}} \text{/cmd\_vel} \xrightarrow{\text{Go2 RL Policy}}$$

- **`velocity_smoother`**: 加速度上限 `max_accel: [1.5, 1.2, 2.0]`（第5章と統一）で司令を滑らかに制限し、急加速・急ブレーキ転倒を防止します。
- **`collision_monitor` (`FootprintApproach`)**: 直近の `/scan` とフットプリントから衝突までの時間（`time_before_collision: 0.6 s`）を監視し、緊急衝突を防ぎます。
- **`bt_navigator` + `behavior_server`**: 進行不能時の回復動作（`Spin`, `BackUp`, `Wait`）や再計画を Behavior Tree で統括します。

---

## 5. 実行手順: 2 部屋アリーナ自律横断ナビゲーション

### 5.1 ターミナル 1 (`isaac` 環境): Go2 物理シミュレータ＋ROS 2 ブリッジ起動
```bash
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/home/kuzuhara/miniforge3/envs/isaac/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib"

~/miniforge3/envs/isaac/bin/python \
  06_code_based_sensors_and_ros2_bridge/scripts/go2_sensors_ros2.py \
  --headless
```
> 画面あり（GUI）で確認したい場合は `--headless` を省略してください。

### 5.2 ターミナル 2 (`ros2_nav` 環境): SLAM Toolbox + Nav2 (+ RViz2) 起動
```bash
conda activate ros2_nav
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42

# ヘッドレス / CLI のみで実行する場合（use_rviz:=false）
ros2 launch 07_slam_and_nav2_navigation/launch/go2_slam_nav2.launch.py use_rviz:=false

# デスクトップ環境で RViz2 も同時に開く場合（デフォルト use_rviz:=true）
# ros2 launch 07_slam_and_nav2_navigation/launch/go2_slam_nav2.launch.py
```
`RViz2` を開いた場合は、`config/go2_nav.rviz` により地図 `/map`・レーザー `/scan`・3D 点群 `/lidar/points`・カメラ画像 `/camera/rgb/image_raw`・グローバルパス・Go2 フットプリントが可視化され、ツールバーの **`2D Goal Pose`** ボタンで任意の目的地をクリック指示できます。

### 5.3 ターミナル 3 (`ros2_nav` 環境): Python スクリプトでゴール送信＆自動検証
スタート地点 `(-3.5, -2.0)`（左側の部屋）から、中央仕切り壁の出入口（幅 2.8 m）を通過して反対側の部屋 `(3.5, 2.0)` へ向かうゴールを送信します：

```bash
conda activate ros2_nav
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42

python 07_slam_and_nav2_navigation/scripts/send_nav_goal.py \
  --goal-x 3.5 \
  --goal-y 2.0 \
  --timeout 180
```

---

## 6. 実測検証結果（全自動走行成功ログと可視化）

### 6.1 実際の走行ログ（`send_nav_goal.py` 出力抜粋）
実際の連続検証ランにおいて、Go2 は 1 回のリカバリ停止もなく滑らかに出入口を通過し、**約 47 秒で `GoalStatus.STATUS_SUCCEEDED`（終了コード 0）** を達成しました：

```text
[INFO] [go2_nav_goal_runner]: SLAM /map, TF map->base_link, and Nav2 action server are all ready.
[INFO] [go2_nav_goal_runner]: Sending NavigateToPose goal: (3.50, 2.00, yaw=0.00)
[INFO] [go2_nav_goal_runner]: Goal accepted! Navigating...
[INFO] [go2_nav_goal_runner]: Progress: pos=(-3.49, -2.06), distance_remaining=8.07 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(-2.33, -1.59), distance_remaining=6.88 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(-1.11, -1.02), distance_remaining=5.56 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(0.08, -0.41), distance_remaining=4.22 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(1.24, 0.18), distance_remaining=2.95 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(2.38, 0.94), distance_remaining=1.58 m
[INFO] [go2_nav_goal_runner]: Progress: pos=(3.49, 1.88), distance_remaining=0.21 m
Saved SLAM + Nav2 path figure to .../07_slam_and_nav2_navigation/images/slam_map_and_nav2_path.png
[INFO] [go2_nav_goal_runner]: Navigation SUCCEEDED (GoalStatus.STATUS_SUCCEEDED)!
```

### 6.2 シミュレータ内の走行シーン (`go2_navigating_arena_sim.png`)
![出入口を通過して反対側の部屋へ歩く Unitree Go2](images/go2_navigating_arena_sim.png)

シミュレーション時刻 $t = 45.02\text{ s}$ の俯瞰カメラ画像では、Go2 が左右の壁と柱を回避しながら中央仕切り壁の出入口を直立姿勢のまま通り抜ける瞬間が確認できます。

### 6.3 SLAM 占有格子地図と実測走行軌跡 (`slam_map_and_nav2_path.png`)
![SLAM Toolbox 占有格子地図と Nav2 自律走行軌跡](images/slam_map_and_nav2_path.png)

- **黒ピクセル（占有壁）**: 外周 4 壁、中央仕切り壁、および 4 つの色付き障害物柱の輪郭が正確にマッピングされています。
- **青破線（`/plan`）**: 初期地点（緑丸 `(-3.5, -2.1)`）から出入口を通ってゴール（オレンジ星 `(3.5, 2.0)`）へ引かれた大域計画経路。
- **赤実線（`/odom` 実測軌跡）**: スタート後すぐに向きを整え、壁やドア枠に接触することなく一直線に出入口を越え、ゴールのオレンジ星まで完璧に到達しています。

---

## 7. おわりに & さらなる発展課題

以上で、**Mamba による環境構築 $\rightarrow$ Isaac Sim 基礎 $\rightarrow$ PPO 強化学習の理論と報酬設計 $\rightarrow$ Isaac Lab 学習＆書き出し $\rightarrow$ Isaac Sim デプロイ $\rightarrow$ コードによる RGB-D・LiDAR マウントと ROS 2 Jazzy ブリッジ $\rightarrow$ SLAM Toolbox + Nav2 自律ナビゲーション** までの一気通貫パイプラインが完成しました。

今後の発展として、ぜひ以下のテーマにも挑戦してみてください：
1. **3D 点群（`/camera/depth/image_rect_raw` または `/lidar/points`）を使った Voxel Layer / STVL 障害物回避**（床より高い机や低い段差の検知）
2. **不整地（階段・スロープ・荒地）向け Isaac Lab ポリシー学習**への拡張（`rough` 環境コンフィグと Height Scanner 観測の追加）
3. **Nav2 Waypoint Follower** を使った複数部屋巡回パトロールタスクの実装
