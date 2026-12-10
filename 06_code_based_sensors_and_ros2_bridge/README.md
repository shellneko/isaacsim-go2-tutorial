# 第6章: コードによる RGB-D カメラ・360° LiDAR マウントと ROS 2 Jazzy ブリッジ

この章では、GUI（Isaac Sim 画面上のドラッグ＆ドロップや OmniGraph ノード手動配線）を一切使わずに、**すべて Python コードで Unitree Go2 に RGB-D カメラと 360° RTX LiDAR を取り付け**、ROS 2 Jazzy トピック（`/scan`, `/lidar/points`, `/camera/rgb/image_raw`, `/camera/depth/image_rect_raw`, `/odom`, `/tf`, `/tf_static`, `/clock`, `/cmd_vel`）として双方向ブリッジする仕組みを解説します。

---

## 1. この章のファイル構成

```text
06_code_based_sensors_and_ros2_bridge/
├── README.md
├── images/
│   ├── go2_sensor_frames.png         # 座標系 (odom -> base_link -> sensor frames) 概念図
│   ├── go2_mounted_sensors_sim.png   # コード装着された Go2 上のカメラ・LiDAR 実機レンダリング
│   ├── rgbd_capture.png              # Go2 前方 RGB-D カメラからの実測カラー画像・深度マップ
│   └── lidar_scan_plot.png           # 360° RTX LiDAR スキャンの 2D 平面プロット（実測）
└── scripts/
    └── go2_sensors_ros2.py           # 屋内アリーナ + RL 歩行 + コードセンサ装着 + ROS 2 Jazzy ブリッジ
```

---

## 2. 座標系（TF ツリー）とコード装着の仕組み

![Go2 センサ座標系と TF ツリー](images/go2_sensor_frames.png)

### 2.1 なぜ GUI ではなく Python コードで装着するのか？
Isaac Sim の GUI 操作でカメラや OmniLidar をロボットへドラッグ＆ドロップすると、ステージ固有のファイルに依存してしまい、再現性・バージョン管理（Git）・自動テストが困難になります。  
USD（Universal Scene Description）の **階層構造（親 Prim に子 Prim をぶら下げるだけで親の剛体姿勢に自動追従する仕様）** を Python から利用すれば、数行のコードで 100% 再現可能なセンサ搭載が実現できます。

### 2.2 `/World/Go2/base` 配下への階層マウント構造

`go2_sensors_ros2.py` では、`RobotPolicyRunner` がスポーンした `/World/Go2` の胴体剛体リンク **`/World/Go2/base`** の直下に、以下の子 Prim をコード生成しています：

```text
/World/Go2/base                       (base_link)
├── camera_housing                    (視覚用の暗色ボックス：コライダ無し)
├── rgbd_camera                       (Isaac Sim Camera Prim: +0.32m 前, +0.06m 上)
├── lidar_housing                     (視覚用の円柱台座：Z=+0.095m, 高さ0.065m, コライダ無し)
└── rtx_lidar                         (OmniLidar Example_Rotary_2D: +0.08m 前, +0.18m 上)
```

> **物理干渉と自己遮蔽を防ぐ 2 つの重要テクニック**
> 1. **ハウジングは「物理コライダ無し (`visual only`)」にする**: USD 上の視覚メッシュ（`UsdGeom.Cube` / `UsdGeom.Cylinder`）には `UsdPhysics.CollisionAPI` を付けないことで、Go2 の頭や背中の衝突形状（Collider）を歪めず、歩行ポリシーへの影響をゼロに抑えます。
> 2. **LiDAR の高さは台座および胴体より明確に上 (`z = +0.18 m`) に離す**: RTX LiDAR は視覚メッシュにもレイキャストするため、台座円柱（上端 `z = 0.095 + 0.0325 = 0.1275 m`）と胴体より上に LiDAR スキャン原点（`z = 0.18 m`）を配置することで、機体自身への誤検出（Self-hit）を完全に防ぎます。

### 2.3 Isaac Sim 6.1 での `Lidar.create` ローカル座標指定の注意点
Isaac Sim 6.1 の実験的 RTX センサ API（`isaacsim.sensors.experimental.rtx.Lidar`）でロボットの子 Prim として LiDAR を配置する際は、**生成後の `rtx_lidar.prims[0]` に対して `UsdGeom.XformCommonAPI(...).SetTranslate(...)` を呼ぶのではなく、`Lidar.create(..., translations=[list(lidar_offset)])` を直接渡す** 必要があります。

`Lidar.create` 内部では、生成されるリファレンスルート `/World/Go2/base/rtx_lidar` にローカル平行移動をオーサリングします。後付けで子要素側を変更しても親リファレンスとの変換が噛み合わず原点 `(0, 0, 0)`（Go2 胴体メッシュ内部）に取り残されるため、`translations=[[0.08, 0.0, 0.18]]` 引数を明示するのが確実です。

### 2.4 コードマウントした Go2 の実機確認画像
![コードで RGB-D カメラと LiDAR を搭載した Unitree Go2](images/go2_mounted_sensors_sim.png)

頭頂部背面に密着した円柱台座（`lidar_housing`）の上に 360° RTX LiDAR が配置され、頭部前方（Go2 既存フロントカメラ直上）に暗色 RGB-D カメラユニット（`camera_housing` ＋ `rgbd_camera`）がコードのみで整然と取り付けられています。

---

## 3. センサデータの取得と ROS 2 メッセージ変換の仕組み

### 3.1 RGB-D カメラ (`Camera` ＋ ROS Optical Frame 変換)
`isaacsim.sensors.camera.Camera` を解像度 `640×480`・焦点距離 `set_focal_length(1.8)`（Intel RealSense D435i に近い約 60° 水平画角、`fx ≈ 549.7 px`）で生成し、`rgbd_cam.add_distance_to_image_plane_to_frame()` を有効化します。

- **CUDA テンソル安全変換 (`to_numpy`)**: `World(..., backend="torch", device="cuda")` 環境では `get_intrinsics_matrix()` や一部フレーム配列が GPU Tensor で返ることがあるため、必ず `.detach().cpu().numpy()` を経由してホスト NumPy 配列へ変換します。
- **ROS 2 配信**:
  - `/camera/rgb/image_raw` (`sensor_msgs/Image`, `encoding="rgb8"`)
  - `/camera/depth/image_rect_raw` (`sensor_msgs/Image`, `encoding="32FC1"`, メートル単位の `distance_to_image_plane`)
  - `/camera/camera_info` (`sensor_msgs/CameraInfo`, 内部パラメータ行列 $K, P$)
- **光学座標系 (`camera_optical_frame`)**:
  Isaac Sim のワールド／ロボット標準座標（前 $+X$・左 $+Y$・上 $+Z$）に対し、ROS カメラ画像規約（右 $+X$・下 $+Y$・光軸奥行き $+Z$）へ合わせるため、`/tf_static` にクォータニオン **`(x=-0.5, y=0.5, z=-0.5, w=0.5)`** で `camera_link -> camera_optical_frame` を配信しています。

![Go2 前方 RGB 画像と Depth 画像の実測](images/rgbd_capture.png)

左側のカラー画像では中央仕切り壁とその左側の出入口（奥の緑柱）および床グリッドが歪みなく映り、右側の `32FC1` 深度画像では床（1.5〜7m のグラデーション）、仕切り壁（約 3.3m・水色）、奥の空間が正確なメートル単位の距離として得られています。

### 3.2 360° RTX LiDAR (`Example_Rotary_2D` ＋ GMO 解析)
1. **Lidar 作成とウォームアップガード**:
   `Lidar.create(path="/World/Go2/base/rtx_lidar", config="Example_Rotary_2D", tick_rate=10.0, translations=[[0.08, 0.0, 0.18]])` を `LidarSensor(..., annotators=["generic-model-output"])` でラップします。初期数フレームは GMO バッファ長が `0` のため、`len(gmo_raw) > 28` をチェックしてから `parse_generic_model_output_data(gmo_raw)` を呼びます。
2. **球面座標 (Spherical) から直交座標・`LaserScan` への変換**:
   `Example_Rotary_2D` の GMO データは `CoordsType.SPHERICAL`（`x`: 方位角 [deg], `y`: 仰角 [deg], `z`: 距離 [m]）で返ります。これをラジアン変換し、以下を算出します：
   $$x_l = r \cos(\text{el}) \cos(\text{az}), \quad y_l = r \cos(\text{el}) \sin(\text{az}), \quad z_l = r \sin(\text{el})$$
   さらに $0.35\text{ m} \le r \le 25.0\text{ m}$ でフィルタ後、$|z_l| \le 0.35\text{ m}$ の水平点群を `-π`〜`+π` の **360 ビン（1° 刻み）** へ最小距離集約（`np.minimum.at`）して **`/scan` (`sensor_msgs/LaserScan`)** と **`/lidar/points` (`sensor_msgs/PointCloud2`)** の両方を 10 Hz で配信します。

![360° RTX LiDAR スキャンプロット](images/lidar_scan_plot.png)

`lidar_scan_plot.png` は `14 m × 10 m` 屋内アリーナの 360° スキャン実測です。周囲の外壁、中央仕切り壁の出入口、手前の柱、奥部屋の壁まで機体の自己干渉ゼロでくっきり描かれています。

### 3.3 シミュレーション時刻 (`/clock`) と 1× リアルタイムペーシング (`--rtf 1.0`)
SLAM Toolbox や Nav2（`use_sim_time: true`）は `/clock` に基づいて TF 補間とタイムアウト判定を行います。ヘッドレス高速 GPU では何倍もの速度で時間が進んでしまい Nav2 の処理（20 Hz）が追いつかなくなるため、`go2_sensors_ros2.py` では `--rtf 1.0`（デフォルト）により毎レンダーフレーム（`0.02 s`）の壁時計経過時間を調整してリアルタイム同期を保っています。

また、`Isaac Sim` 側（`isaac` 環境）の組み込み ROS 2 Jazzy と別プロセスの `ros2_nav` 環境（RoboStack Jazzy）を同一 DDS ネットワークで通信させるため、以下の環境変数を統一しています：
- `ROS_DISTRO=jazzy`
- `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`
- `ROS_DOMAIN_ID=42`

---

## 4. 配信・購読トピック一覧

| トピック名 | 型 | 方向 | 周期 / 用途 |
|---|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | Sim $\rightarrow$ ROS 2 | 50 Hz（シミュレーション時刻同期） |
| `/tf` | `tf2_msgs/TFMessage` | Sim $\rightarrow$ ROS 2 | 50 Hz（`odom -> base_link`） |
| `/tf_static` | `tf2_msgs/TFMessage` | Sim $\rightarrow$ ROS 2 | Transient Local（`base_link -> lidar_link`, `camera_link -> camera_optical_frame`） |
| `/odom` | `nav_msgs/Odometry` | Sim $\rightarrow$ ROS 2 | 50 Hz（ワールド姿勢・ボディローカル速度） |
| `/scan` | `sensor_msgs/LaserScan` | Sim $\rightarrow$ ROS 2 | 10 Hz / 360 ビン（SLAM Toolbox・Nav2 コストマップ入力） |
| `/lidar/points` | `sensor_msgs/PointCloud2` | Sim $\rightarrow$ ROS 2 | 10 Hz（3D 点群可視化） |
| `/camera/rgb/image_raw` | `sensor_msgs/Image` | Sim $\rightarrow$ ROS 2 | 10 Hz（640×480 `rgb8`） |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` | Sim $\rightarrow$ ROS 2 | 10 Hz（640×480 `32FC1` [m]） |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | Sim $\rightarrow$ ROS 2 | 10 Hz（カメラ内部行列） |
| `/cmd_vel` | `geometry_msgs/Twist` | ROS 2 $\rightarrow$ Sim | 速度指令購読（`0.5 s` ウォッチドッグ＋加速度制限付き） |

---

## 5. 実行手順とライブ疎通検証の結果

### 5.1 ターミナル 1 (`isaac` 環境): ブリッジとシミュレータ起動
```bash
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/home/kuzuhara/miniforge3/envs/isaac/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib"

~/miniforge3/envs/isaac/bin/python \
  06_code_based_sensors_and_ros2_bridge/scripts/go2_sensors_ros2.py \
  --headless \
  --duration 30 \
  --capture-dir 06_code_based_sensors_and_ros2_bridge/images
```

### 5.2 ターミナル 2 (`ros2_nav` 環境): トピック受信・`/cmd_vel` 走行の実測検証
別ターミナルで `ros2_nav` 環境を有効化（同じ `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `ROS_DOMAIN_ID=42`）して全 9 トピックの受信と `/cmd_vel`（`vx=0.45 m/s, wz=0.45 rad/s`, 4.5 秒間）を送信した実測結果は以下の通りです：

```text
TOPICS_RECEIVED: 9 / 9
  /camera/camera_info: (640, 480, 549.7)
  /camera/depth/image_rect_raw: (640, 480, '32FC1', 1228800)
  /camera/rgb/image_raw: (640, 480, 'rgb8', 921600)
  /clock: 14.619999673
  /lidar/points: 457022
  /odom: (-3.489, -2.059, 0.331, -0.228)
  /scan: (360, 360)
  /tf: ['odom->base_link']
  /tf_static: ['base_link->lidar_link', 'base_link->camera_link', 'camera_link->camera_optical_frame']
DISPLACEMENT_M: 0.967, DYAW_RAD: 0.618, FINAL_Z: 0.326
```

- 全 **9 / 9 トピック** が期待通りの解像度・エンコーディング・360/360 有効スキャンビン・静的 TF ツリーで受信でき、
- `/cmd_vel` による指令で Go2 が **`0.967 m` 移動・`+0.618 rad` 旋回** し、高さ **`0.326 m`** で直立歩行を保てることが確認できました。

---

## 6. 次章へのつながり

すべてのセンサ出力・オドメトリ・`/cmd_vel` 制御が ROS 2 Jazzy 上で繋がりました。最終章の **[第7章: SLAM Toolbox + Nav2 自律ナビゲーション](../07_slam_and_nav2_navigation/README.md)** では、未知の 2 部屋アリーナをリアルタイムでマッピングしながら（SLAM Toolbox）、障害物と壁を避けて反対側の部屋へ自律歩行する（Nav2）完全統合システムを動かします。
