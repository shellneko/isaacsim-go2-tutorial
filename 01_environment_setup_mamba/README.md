# 第1章: Mamba による完全再現可能な環境構築

この章では、**Isaac Sim 6.1 / Isaac Lab v3.0.0-EA** と **ROS 2 Jazzy / Nav2 / SLAM Toolbox** を、システムの `apt` 環境を汚さずに **Mamba（Miniforge3）** でクリーンに構築します。

---

## 1. なぜ Mamba を使うのか？

ロボティクス開発では「CUDA / PyTorch / Python 3.12（強化学習側）」と「ROS 2 / Nav2 / SLAM Toolbox / PCL（自律航法側）」で要求される Python バージョンや共有ライブラリ（`libstdc++`, `libprotobuf`, `yaml-cpp` 等）が衝突しがちです。

`mamba`（C++ 実装の高速な `conda` 互換パッケージマネージャ）を使うと、以下のメリットが得られます。

1. **仮想環境の完全分離**: `isaac` 環境（Python 3.12）と `ros2_nav` 環境（RoboStack ROS 2 Jazzy）を独立ディレクトリに閉じ込め、OS 本体の環境（Ubuntu 22.04 でも 24.04 でも可）に依存しません。
2. **高速な依存解決**: 膨大な ROS 2 パッケージ群（数百パッケージ）の依存関係を数秒〜十数秒で解決します。
3. **YAML による再現性**: [`envs/isaac_env.yml`](./envs/isaac_env.yml) と [`envs/ros2_nav_env.yml`](./envs/ros2_nav_env.yml) を使えば、別マシンでも同じ構成を再構築できます。

---

## 2. システム要件

本チュートリアルの動作確認環境は以下の通りです。

| 項目 | 要件 / 動作確認構成 |
| :--- | :--- |
| **OS** | Linux x86_64（動作確認: Ubuntu 22.04.5 LTS / GLIBC 2.35） |
| **GPU** | NVIDIA RTX シリーズ（RTX 3080 / 4090 / RTX PRO 等、VRAM 12 GB 以上推奨、RTX 機能必須）<br/>※ 動作確認 GPU: NVIDIA RTX PRO 6000 Blackwell（Driver `580.196.07`） |
| **NVIDIA Driver** | CUDA 12.x 対応の最新系ドライバ（550 以上推奨） |
| **ディスク空き容量** | 約 35〜45 GB（Isaac Sim 拡張キャッシュ、Nucleus アセットキャッシュ、ROS 2 群） |

---

## 3. Miniforge3 (Mamba) のインストール

まだ `mamba` が入っていない場合は、Miniforge3 をホームディレクトリへインストールします。

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
"$HOME/miniforge3/bin/mamba" --version
```

（任意）シェル起動時に毎回使えるように初期化する場合：
```bash
~/miniforge3/bin/mamba shell init --shell bash
source ~/.bashrc
```

---

## 4. 環境 1 (`isaac`): Isaac Sim 6.1 + Isaac Lab v3.0.0-EA の構築

### 4.1 重要なバージョン対応ルール
Isaac Lab は Isaac Sim のマイナーバージョンと厳密に対応しています。
- **Isaac Sim `6.1.0.0`** には、Isaac Lab の **`v3.0.0-EA`** タグが対応します（`v3.0.0` 以降は Isaac Sim 6.2.0.0 向けになっています）。

リポジトリ同梱の [`envs/isaac_env.yml`](./envs/isaac_env.yml) の内容を確認しましょう。

```yaml
name: isaac
channels:
  - conda-forge
dependencies:
  - python=3.12
  - pip
  - cmake
  - pip:
      - isaacsim[all,extscache]==6.1.0.0
      - --extra-index-url https://pypi.nvidia.com
```

### 4.2 環境作成と PyTorch / Isaac Lab のインストール

```bash
# 1. Mamba で base 環境を作成（Isaac Sim 6.1.0.0 も pip 経由で導入）
mamba env create -f 01_environment_setup_mamba/envs/isaac_env.yml
mamba activate isaac

# 2. CUDA 12.8 対応 PyTorch の導入（Blackwell / RTX 40・50 系まで完全対応）
pip install --upgrade torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# 3. Isaac Sim EULA 同意環境変数を設定して、動作と CUDA を確認
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
python -c "import torch, isaacsim; print(torch.__version__, torch.cuda.is_available(), isaacsim.__file__)"

# 4. Isaac Lab v3.0.0-EA をクローンしてインストール（RSL-RL 含む）
git clone --branch v3.0.0-EA https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
./isaaclab.sh -i "rl[rsl-rl]"

# 5. 第4章のグラフ描画・動画書き出し用ツールを導入
pip install matplotlib tensorboard imageio imageio-ffmpeg moviepy==1.0.3
```

> [!TIP]
> **`./isaaclab.sh -i "rl[rsl-rl]"` が何をするか**
> `source/isaaclab`, `source/isaaclab_assets`, `source/isaaclab_tasks`, `source/isaaclab_rl`, `source/isaaclab_physx` などを編集可能パッケージ（editable install）として `isaac` 環境に登録し、強化学習ライブラリ `rsl-rl-lib` をセットアップします。

---

## 5. 環境 2 (`ros2_nav`): ROS 2 Jazzy + Nav2 + SLAM Toolbox の構築

次に、ROS 2 側のパッケージ一式を RoboStack チャンネルから `mamba` でインストールします。

リポジトリ同梱の [`envs/ros2_nav_env.yml`](./envs/ros2_nav_env.yml) は以下の構成になっています。

```yaml
name: ros2_nav
channels:
  - https://prefix.dev/robostack-jazzy
  - conda-forge
dependencies:
  - ros-jazzy-desktop
  - ros-jazzy-navigation2
  - ros-jazzy-nav2-bringup
  - ros-jazzy-slam-toolbox
  - ros-jazzy-teleop-twist-keyboard
  - ros-jazzy-rmw-fastrtps-cpp
  - ros-jazzy-rmw-cyclonedds-cpp
  - ros-jazzy-tf2-tools
  - ros-jazzy-robot-state-publisher
  - ros-jazzy-pointcloud-to-laserscan
  - matplotlib
  - pillow
```

以下のコマンドで一括構築します。

```bash
mamba env create -f 01_environment_setup_mamba/envs/ros2_nav_env.yml
```

> [!IMPORTANT]
> **`set -u`（未定義変数エラー）に関する注意**
> RoboStack の `activate.d` スクリプト（`ros2-ros-workspace_activate.sh`）は `CONDA_BUILD` などの環境変数を参照することがあるため、シェルスクリプト内で `set -euo pipefail` を有効にしている場合は、`conda activate ros2_nav` の前後だけ `set +u` / `set -u` で囲んでください（本リポジトリの [`verify_env.sh`](./scripts/verify_env.sh) でも採用しています）。

---

## 6. 検証スクリプトによる動作チェックと DDS 疎通の仕組み

環境が正しく構築できたら、同梱の検証スクリプトを実行します。

```bash
bash 01_environment_setup_mamba/scripts/verify_env.sh
```

このスクリプトは次の 4 項目を自動検証します。
1. `mamba --version` の確認
2. `isaac` 環境での `torch`, `cuda`, `isaacsim`, `isaaclab`, `isaaclab_tasks`, `rsl_rl` のインポートおよび GPU 認識確認
3. Isaac Sim 内部の ROS 2 Jazzy 共有ライブラリディレクトリ（`exts/isaacsim.ros2.core/jazzy/lib`）の存在確認
4. `ros2_nav` 環境での `nav2_bringup`・`slam_toolbox`・`rviz2` の認識確認

出力の最後に次のように表示されれば成功です。

```text
=== All environment checks PASSED! ===
```

### 6.1 2つの環境間で ROS 2 Jazzy DDS 通信を通すポイント

`isaac` 環境で動く Isaac Sim 6.1 のスクリプトから `ros2_nav` 環境の Nav2 / SLAM Toolbox へ通信する際は、**2つのターミナルで DDS の設定を一致させる**ことが鉄則です。

**ターミナル A（Isaac Sim 側: `isaac` 環境）**
```bash
mamba activate isaac
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$(python -c 'import isaacsim, os; print(os.path.join(os.path.dirname(isaacsim.__file__), "exts/isaacsim.ros2.core/jazzy/lib"))')"
```

**ターミナル B（ROS 2 / Nav2 側: `ros2_nav` 環境）**
```bash
mamba activate ros2_nav
export ROS_DOMAIN_ID=42
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

> [!NOTE]
> **なぜ `LD_LIBRARY_PATH` に `isaacsim.ros2.core/jazzy/lib` が必要なのか？**
> `isaac` 環境自体には RoboStack の ROS 2 が入っていません。代わりに Isaac Sim 6.1 が `exts/isaacsim.ros2.core/jazzy/lib` に自己完結型の Jazzy `rclpy` と C++ DDS ライブラリ（`rmw_fastrtps_cpp` 等）を内蔵しています。`SimulationApp(...)` を起動した後に `isaacsim.ros2.bridge` 拡張を有効化すると、Python スクリプト内でそのまま `import rclpy` が使えるようになります。さらに `LD_LIBRARY_PATH` にこのパスを通すことで、外部ライブラリ検索も確実に解決されます。

---

## 7. トラブルシューティング

- **初回起動が非常に遅い（1〜3 分かかる）**: 初回実行時のみ Vulkan / RTX シェーダキャッシュのコンパイルと AWS S3（`omniverse-content-production.s3-us-west-2.amazonaws.com`）からの USD アセット初回ダウンロード（`/tmp` へキャッシュ）が走るためです。2 回目以降は 5〜8 秒で起動します。
- **`ros2 topic list` に Isaac Sim のトピックが見えない**: 両ターミナルの `ROS_DOMAIN_ID`（例: `42`）と `RMW_IMPLEMENTATION`（例: `rmw_fastrtps_cpp`）が完全に一致しているか確認してください。また、`isaac` 側で `ROS_DISTRO=jazzy` を設定し忘れるとブリッジが正しく初期化されません。

環境が整ったら、[第2章: Isaac Sim 6.1 の基本と Go2 のスポーン](../02_isaac_sim_basics/README.md) へ進みましょう。
