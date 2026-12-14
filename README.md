# OpenArm LeRobot プラグイン

OpenArm 2.0 を、模倣学習フレームワーク [LeRobot](https://huggingface.co/docs/lerobot/index) から VR デバイスまたは OpenArm KER で遠隔操作し、データを収集し、学習したモデルで動かすためのプラグインです。

* **lerobot_robot_openarm**: OpenArm 2.0（Cell なし）の制御用プラグイン
* **lerobot_robot_openarm_cell**: Cell 付きの OpenArm 2.0（リフター付き）の制御用プラグイン
* **lerobot_teleoperator_openarm_vr**: VR デバイスによる遠隔操作用プラグイン
* **lerobot_teleoperator_openarm_ker**: OpenArm KER（リーダーアーム）による遠隔操作用プラグイン

## インストール

Ubuntu 24.04 と Python 3.12 で動作を確認しています。Python のパッケージ管理には [uv](https://docs.astral.sh/uv/) を使用します。

```
sudo apt install curl python3-dev libusb-1.0-0-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/rt-net/openarm-lerobot-plugin.git
cd openarm-lerobot-plugin
uv venv -p 3.12
source .venv/bin/activate
uv pip install --no-sources ./plugins/*
```

4 つのプラグインと、本プラグインに合わせたアールティ版の [LeRobot](https://github.com/rt-net/lerobot/tree/openarm) が、データ収集や学習に必要な依存関係とあわせてインストールされます。

## ライセンス

このリポジトリは Apache License 2.0 で提供します。詳細は [LICENSE](LICENSE) と [NOTICE](NOTICE) を参照してください。
