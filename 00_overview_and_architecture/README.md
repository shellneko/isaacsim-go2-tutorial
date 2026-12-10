# 第0章: 全体構成と技術アーキテクチャ

このリポジトリは、四脚ロボット **Unitree Go2** を題材として、**強化学習による歩行・旋回制御の獲得（Isaac Lab）** から **スタンドアロン物理シミュレータへの統合（Isaac Sim 6.1）**、さらに **Pythonコードによるセンサ搭載と ROS 2 Jazzy ブリッジ構築**、そして **SLAM Toolbox + Nav2 による自律地図生成（SLAM）・自律移動ナビゲーション** までを一気通貫で学ぶための実践チュートリアルです。

本リポジトリに掲載している全スクリプト・全設定ファイル・全学習済みポリシーは、実際に同一環境（Ubuntu 22.04 / NVIDIA GPU / Mamba 仮想環境）で実行・動作確認したうえで作成されています。

---

## 1. まず全体像をつかもう（初心者向け導入）

「強化学習で歩くロボット」と「ROS 2 の SLAM / Nav2 で自律移動するロボット」は、これまで別々の世界として扱われがちでした。しかし実世界の自律四脚ロボットは、次のように**低レイヤーの全身運動制御（Locomotion）**と**高レイヤーの経路計画・自己位置推定（Navigation）**の二層構造で動いています。

1. **高レイヤー（脳・航法担当：ROS 2 Jazzy / SLAM Toolbox / Nav2）**
   - 「今自分が部屋のどこにいるか（`map` → `odom` → `base_link`）」を LiDAR スキャンから推定し、部屋の 2D 地図（`/map`）を描く。
   - 目的地までの障害物を避ける大域経路（Global Plan）と、目の前の障害物を避けながら進むための目標速度指令 `cmd_vel = (vx, vy, wz)`（「前に毎秒 0.4 m、左に毎秒 0.5 rad で曲がれ」）を計算する。
2. **低レイヤー（運動神経・小脳担当：Isaac Lab PPO ポリシー → Isaac Sim 6.1）**
   - Nav2 が出した目標速度 `(vx, vy, wz)` を受け取り、「この速度で安定して歩くには 12 個の関節（各脚の Hip / Thigh / Calf）をどの角度に動かせばよいか」を 50 Hz（0.02 秒ごと）で推論する。
   - 物理エンジン PhysX が 200 Hz（0.005 秒ごと）で PD トルク制御と地面との接触・摩擦をリアルに計算し、Go2 を実際に歩かせる。

このチュートリアルでは、**高レイヤーが命令し、低レイヤー（強化学習ポリシー）が全身でそれを実行し、コードで取り付けた RGB-D カメラと 360° RTX LiDAR のデータが再び高レイヤーへ還流する**という「完全クローズドループ」をゼロから構築します。

---

## 2. システム全体アーキテクチャ

![システム全体アーキテクチャ](./images/system_architecture.png)

本システムは、大きく **3つの実行フェーズ** と **2つの Mamba 仮想環境** で構成されます。

```mermaid
flowchart LR
    subgraph ENV1["Mamba 環境 1: isaac (Python 3.12 + CUDA)"]
        IL["Isaac Lab v3.0.0-EA<br/>4096並列PPO学習"] -->|"policy.pt / policy.onnx<br/>env.yaml / IO_descriptors.yaml"| IS["Isaac Sim 6.1<br/>RobotPolicyRunner (50Hz/200Hz)<br/>+ コード搭載 RGB-D / RTX LiDAR"]
    end

    subgraph DDS["ROS 2 Jazzy DDS (rmw_fastrtps_cpp / ROS_DOMAIN_ID)"]
        UP["/clock, /tf, /tf_static, /odom<br/>/scan, /lidar/points<br/>/camera/rgb/image_raw, /camera/depth/*"]
        DOWN["/cmd_vel (vx, vy, wz)"]
    end

    subgraph ENV2["Mamba 環境 2: ros2_nav (RoboStack Jazzy)"]
        SLAM["SLAM Toolbox<br/>(online_async)"]
        NAV2["Nav2 スタック<br/>(NavfnPlanner + MPPI + Costmaps<br/>+ Velocity Smoother + Collision Monitor)"]
    end

    IS -->|"internal Jazzy bridge"| UP --> SLAM
    UP --> NAV2
    SLAM -->|"/map + map->odom TF"| NAV2
    NAV2 --> DOWN --> IS
```

### なぜ Mamba 環境を 2 つに分けるのか？

初学者の方が最もハマりやすいのが **Isaac Sim の Python バージョンと OS 標準 ROS 2 の衝突問題** です。

- **Isaac Sim 6.1 / Isaac Lab v3.0.0-EA** は **Python 3.12** 上で動作します。
- 一方、Ubuntu 22.04（Jammy）の `apt` で導入できる ROS 2 Humble は Python 3.10 ベースであり、そのまま同一プロセスで混在させると ABI・`rclpy`・GLIBC まわりの不整合が起きやすくなります。
- そこで本ガイドでは、すべての依存パッケージを **Mamba（Miniforge3）** で綺麗に分離・管理します。
  1. **`isaac` 環境**: `python=3.12` + `isaacsim[all,extscache]==6.1.0.0` + `torch (cu128)` + `Isaac Lab v3.0.0-EA`。さらに Isaac Sim 6.1 自身が同梱している **内蔵 ROS 2 Jazzy ライブラリ（`isaacsim.ros2.core/jazzy/lib`）** を有効化することで、OS に ROS 2 を入れなくても Jazzy DDS で外部通信できます。
  2. **`ros2_nav` 環境**: RoboStack の `robostack-jazzy` + `conda-forge` から **ROS 2 Jazzy Desktop / Nav2 / SLAM Toolbox / RViz2** を Mamba だけで一発構築します。これにより Ubuntu 22.04 でも 24.04 でもまったく同じ手順で **ROS 2 Jazzy 同士のクリーンな DDS 通信** が実現します。

---

## 3. 各章のロードマップと到達目標

| 章 | フォルダ | 学ぶ内容・到達目標 | 主な成果物 |
| :--- | :--- | :--- | :--- |
| 第0章 | `00_overview_and_architecture/` | 全体設計、Isaac Sim vs Isaac Lab の役割分担、DDS通信の設計思想 | アーキテクチャ図（本ページ） |
| 第1章 | [01_environment_setup_mamba](../01_environment_setup_mamba/README.md) | Mamba による `isaac`・`ros2_nav` 両環境の構築と DDS 疎通確認 | `isaac_env.yml`, `ros2_nav_env.yml`, `verify_env.sh` |
| 第2章 | [02_isaac_sim_basics](../02_isaac_sim_basics/README.md) | USD / Stage / Prim / World の基礎と Python による物理・Go2 召喚 | `01_hello_world.py`, `02_spawn_go2.py` |
| 第3章 | [03_rl_theory_and_go2_design](../03_rl_theory_and_go2_design/README.md) | PPO、MDP、48次元観測・12次元行動、PD制御、報酬設計と Reward Hacking 対策 | 理論解説・報酬数式リファレンス |
| 第4章 | [04_isaac_lab_go2_training](../04_isaac_lab_go2_training/README.md) | Isaac Lab での 4096 並列学習・報酬チューニング・評価動画と学習曲線出力 | `go2_nav_env_cfg.py`, `train_go2_flat.sh`, `play_go2_flat.sh` |
| 第5章 | [05_isaac_sim_policy_deployment](../05_isaac_sim_policy_deployment/README.md) | `RobotPolicyRunner` による学習済みポリシーの Isaac Sim 6.1 単体デプロイと加速度制限 | `run_go2_policy.py`, `models/` |
| 第6章 | [06_code_based_sensors_and_ros2_bridge](../06_code_based_sensors_and_ros2_bridge/README.md) | GUI を使わずに Python コードのみで RGB-D カメラ・360° RTX LiDAR を装着し ROS 2 配信 | `go2_sensors_ros2.py` |
| 第7章 | [07_slam_and_nav2_navigation](../07_slam_and_nav2_navigation/README.md) | SLAM Toolbox のポーズグラフ最適化、Nav2 の Costmap・Navfn・MPPI・Behavior Tree と実機同等自律走行 | `go2_slam_nav2.launch.py`, `nav2_params.yaml`, `send_nav_goal.py` |

---

## 4. Isaac Sim 6.1 と Isaac Lab の役割の違い

初めて NVIDIA Isaac エコシステムに触れる方が混同しやすい2つのツールの違いを最初に整理しておきましょう。

- **Isaac Sim 6.1（物理・光線追跡レンダリング・ロボティクス基盤）**
  - OpenUSD（Universal Scene Description）ベースの 3D シーン構築、PhysX 物理シミュレーション、NVIDIA RTX によるカメラ／LiDAR シミュレーション、ROS 2 ブリッジを提供する**「汎用ロボットシミュレータ本体」**です。
  - 単体では 1 台〜数台のロボットにセンサや工場環境を配置して「実機さながらのテスト」を行う用途に向いています。
- **Isaac Lab v3.0.0-EA（強化学習フレームワーク）**
  - Isaac Sim の上に構築された、**「超高速・超並列ロボット強化学習ライブラリ」**です（旧 Isaac Gym + Orbit の後継）。
  - GPU テンソルを CPU に戻さずに、**4,096 台の Go2 を 1 枚の GPU 上で同時に走らせ、毎秒 約 29万ステップ（約 300,000 steps/s）** で PPO の経験収集と勾配更新を行います。

つまり、**「Isaac Lab で 4096 並列の特訓を行って賢い神経回路（`policy.pt`）を作り、その頭脳を Isaac Sim 6.1 の 1 台の Go2 に移植して、高精度センサ（RGB-D + RTX LiDAR）と ROS 2 Nav2 で賢く走らせる」**のが本チュートリアルの黄金パターンです。

次は [第1章: Mamba による環境構築](../01_environment_setup_mamba/README.md) に進みましょう。
