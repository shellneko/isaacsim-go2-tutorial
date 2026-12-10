# Isaac Sim 6.1 + Isaac Lab + ROS 2 Jazzy (SLAM Toolbox + Nav2) で学ぶ Unitree Go2 自律ナビゲーション完全チュートリアル

このリポジトリは、NVIDIA **Isaac Sim 6.1** と **Isaac Lab（v3.0.0-EA）** の環境構築（Mamba 前提）からスタートし、四足歩行ロボット **Unitree Go2** の歩行・旋回ポリシーを強化学習でゼロから獲得し、**GUI を一切使わず Python コードのみ** で RGB-D カメラと 360° RTX LiDAR を装着して **ROS 2 Jazzy（SLAM Toolbox + Nav2）** で未知アリーナを自律歩行させるまでの、全工程・実行確認済みの日本語チュートリアルガイドです。

---

## 全体アーキテクチャとパイプライン

![全体システムアーキテクチャ](00_overview_and_architecture/images/system_architecture.png)

本チュートリアルは「強化学習による下位歩行制御（50 Hz / GPU PhysX 200 Hz）」と「ROS 2 SLAM + Nav2 による上位自律ナビゲーション（10〜20 Hz / DDS）」を明確に分離して統合しています：

1. **下位制御（Isaac Lab $\rightarrow$ Isaac Sim 6.1）**: 指令速度 $(v_x, v_y, \omega_z)$ を受け取り、48 次元観測と PPO 方策から 12 関節の目標角度を 50 Hz で計算して直立歩行・旋回・停止を実現。
2. **コード搭載センサ（Python API のみ）**: `/World/Go2/base` 直下に RGB-D カメラと 360° RTX LiDAR（`Example_Rotary_2D`）をプログラムで配置し、`/scan`, `/camera/*`, `/odom`, `/tf`, `/clock` を配信。
3. **上位ナビゲーション（ROS 2 Jazzy）**: SLAM Toolbox がリアルタイム地図構築と自己位置補正を行い、Nav2（Navfn + Regulated Pure Pursuit + Velocity Smoother + Collision Monitor）が `/cmd_vel` を指令して壁・障害物を回避しながら目的地へ到達。

---

## 検証済みソフトウェア構成（すべて実機実行確認済み）

すべての依存環境は **Mamba（Miniforge3）** で独立した 2 環境（`isaac` と `ros2_nav`）に分離して構築しています。

| コンポーネント | 採用環境 / バージョン（実測確認済み） | 備考 |
|---|---|---|
| **パッケージマネージャ** | Mamba / Miniforge3 | 全依存パッケージを 2 環境へ分離管理 |
| **シミュレータ** | NVIDIA Isaac Sim **`6.1.0.0`**（Python `3.12.16`） | Mamba `isaac` 環境へ `pip` 導入、`torch 2.11.0+cu128` |
| **強化学習フレームワーク** | NVIDIA Isaac Lab **`v3.0.0-EA`** + RSL-RL | `UnitreeGo2FlatNavEnvCfg`（4,096 並列 GPU 学習） |
| **ROS 2 ミドルウェア** | ROS 2 **Jazzy Jalisco** (`robostack-jazzy` + `rmw_fastrtps_cpp`) | `isaac` 内蔵 Jazzy と `ros2_nav` 環境で `ROS_DOMAIN_ID=42` 連携 |
| **SLAM** | **SLAM Toolbox `2.8.5`** (`online_async`) | Ceres Solver (`SPARSE_NORMAL_CHOLESKY`) |
| **ナビゲーション** | **Nav2 (`nav2_bringup` `1.3.14`)** + RViz2 | `NavfnPlanner` + `RegulatedPurePursuitController` |

---

## 各章の構成と学習ロードマップ

基礎から一歩ずつ積み上げるため、章ごとにフォルダが分かれています。初心者の方は **第0章から順番に** 進めることを推奨します。

| 章 | フォルダ / ドキュメント | 主な内容と到達目標 |
|---|---|---|
| **第0章** | [00_overview_and_architecture/README.md](00_overview_and_architecture/README.md) | 全体像、なぜ階層型制御（RL＋Nav2）にするのか、Mamba 2 環境分離の設計思想 |
| **第1章** | [01_environment_setup_mamba/README.md](01_environment_setup_mamba/README.md) | Mamba による `isaac` / `ros2_nav` 環境の構築手順と DDS 通信の疎通検証 |
| **第2章** | [02_isaac_sim_basics/README.md](02_isaac_sim_basics/README.md) | 初心者向け Isaac Sim 入門（USD・Stage・Prim・World・Articulation）、Go2 スポーン実習 |
| **第3章** | [03_rl_theory_and_go2_design/README.md](03_rl_theory_and_go2_design/README.md) | PPO（GAE・Clipped Surrogate）・PD 制御・48 次元観測・**報酬設計（0.14m 腹ばい／0.34m 棒立ち問題の解決）** の深掘り理論 |
| **第4章** | [04_isaac_lab_go2_training/README.md](04_isaac_lab_go2_training/README.md) | Isaac Lab での 1,000 iter 並列強化学習（約 5.7 分・9,830 万ステップ）、学習曲線分析と `policy.pt` / `env.yaml` 書き出し |
| **第5章** | [05_isaac_sim_policy_deployment/README.md](05_isaac_sim_policy_deployment/README.md) | スタンドアロン Isaac Sim 6.1 への `RobotPolicyRunner` 導入、5 段階歩行・旋回追従検証（最低胴体高 `0.317 m`） |
| **第6章** | [06_code_based_sensors_and_ros2_bridge/README.md](06_code_based_sensors_and_ros2_bridge/README.md) | **GUI 不使用のコードベース** による RGB-D カメラ＆360° RTX LiDAR 搭載、TF ツリー、全 9 トピック ROS 2 ブリッジ検証 |
| **第7章** | [07_slam_and_nav2_navigation/README.md](07_slam_and_nav2_navigation/README.md) | SLAM Toolbox・Nav2 内部原理の深掘り解説と、2 部屋アリーナ横断ナビゲーションの実測成功デモ |

---

## クイックスタート（動作確認済みの最終デモをすぐ試す）

すでに第1章（`isaac` / `ros2_nav` の Mamba 環境）を構築済みであれば、第4章で学習・第5章に同梱済みのポリシーを使い、すぐに最終章の自律ナビゲーションを実行できます。

**ターミナル 1（シミュレータ＋センサ＋ROS 2 ブリッジ起動）:**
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

**ターミナル 2（SLAM Toolbox + Nav2 起動）:**
```bash
conda activate ros2_nav
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42

ros2 launch 07_slam_and_nav2_navigation/launch/go2_slam_nav2.launch.py use_rviz:=false
```

**ターミナル 3（自律ゴール送信＆地図・走行軌跡保存）:**
```bash
conda activate ros2_nav
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42

python 07_slam_and_nav2_navigation/scripts/send_nav_goal.py \
  --goal-x 3.5 --goal-y 2.0 --timeout 180
```

成功すると `Navigation SUCCEEDED (GoalStatus.STATUS_SUCCEEDED)!` が出力され、`07_slam_and_nav2_navigation/images/slam_map_and_nav2_path.png` に構築地図と実行軌跡が保存されます。
