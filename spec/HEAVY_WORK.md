# 重い作業の一覧（機械が要るもの）

機械の力や時間が要る作業を、ふだんの作業から切り離してここにまとめます。
今は軽い作業（下の「いまできる作業」）を先に進め、ここにある作業は機械の準備ができてから行います。

- 決まり：重い計算は 1 日 1 件。始める前に判定の基準を書いてから回す。
- スペックは**目安**です。ソフトの公式の要件は版で変わるので、着手するときに各リンクで確かめます。
- 「最低」は動くかどうかの線、「推奨」は待ち時間が苦にならない線です。

## 一覧

| # | 作業 | やる事 | 最低スペック | 推奨スペック | どこで |
| --- | --- | --- | --- | --- | --- |
| H1 | 長時間の安定性試験（V5） | 1 kHz の制御でシミュレーション時間 24 時間分を回し、発散・NaN・メモリの増え方・範囲の端を越えた回数を記録する（ダミーと MuJoCo） | 4 コア、メモリ 8 GB、空き 10 GB、数時間スリープしない設定 | 8 コア、16 GB | 手元の PC か GitHub Actions（1 ジョブ 6 時間までなので分割） |
| H2 | 異常入力の試験とサニタイザー（V5） | ランダムな入力・壊れた入力を大量に流す（Python は hypothesis、C++ は ASan・UBSan と libFuzzer、Rust は cargo-fuzz） | Linux（WSL2 可）、4 コア、8 GB、空き 20 GB | 8 コア、16 GB | WSL2 か CI |
| H3 | 時間の計測（V6） | L1・L2・先読みが 1 kHz の 1 周期（1 ms）に収まるかを測り、前回より 20 % 遅くなったら止める | どの x64 でも可。ただし毎回同じ機械・電源は高パフォーマンス・他の重い処理を止める | 計測専用に決めた 1 台（ノート PC なら電源につなぐ） | 手元の PC（CI の機械は毎回違うので比べられない） |
| H4 | 研究側の大きな再計算 | simulation_AMBAC の段階の再実行や多数の試行（例：段階 37 の追試、条件の総当たり） | 4 コア、8 GB | 8〜16 コア、16〜32 GB（試行をコアの数だけ並べる） | 手元の PC か クラウド |
| H5 | C++ コアの組み立て（ambac-cpp） | C++20 と Eigen でコアを作り、C ABI と Python 向けの wheel（nanobind、scikit-build-core）を Windows・Linux・macOS で作る | 4 コア、8 GB、空き 20 GB（Visual Studio 2022 Build Tools が約 10 GB） | 8 コア、16 GB、SSD | CI が主。手元は Windows で確かめる |
| H6 | MuJoCo のプラグイン（C++） | MuJoCo（4.1.0 に固定）をソースから組み、AMBAC の機能をプラグインとして読み込ませる | 4 コア、8 GB、空き 15 GB | 8 コア、16 GB | CI と手元 |
| H7 | ROS 2 | WSL2 + Ubuntu 24.04 + ROS 2 Jazzy に URDF と最小のノードを 1 つ置き、AMBAC の機能をノードから呼ぶ。Gazebo の表示は任意 | WSL2 に 4 コア・8 GB を割り当て、空き 40 GB | 8 コア、16 GB 以上、SSD 空き 100 GB、Gazebo を使うなら OpenGL が動く GPU | 手元の PC（いまは機械の力が足りず保留） |
| H8 | Unity | C# から C ABI を呼ぶ（P/Invoke）最小の場面を作る | Unity 6 の公式要件どおり（DX11/12 が動く GPU）、8 GB | 16 GB 以上、単体の GPU | 手元の PC |
| H9 | UE5・Maya（必要になったら） | 詳しい 3D 表示 | 16 GB、単体の GPU | 32 GB、VRAM 8 GB 以上の GPU | 手元の PC |
| H10 | GPU でまとめて計算（任意） | MuJoCo の MJX（JAX）で多数の条件を一度に回す | NVIDIA GPU（CUDA 12 系、VRAM 8 GB）、Linux か WSL2 | VRAM 16 GB 以上 | 手元の PC か クラウド |

### 先にやるときの順番の案

1. H3（時間の計測）：今の PC でできます。ただし同じ機械で比べる必要があるので、計測に使う 1 台を決めます。
2. H1・H2 の短い版：CI で毎回（数分）。長い版は週に 1 回、手元か CI で。
3. H5・H6：C++ に入るとき。CI が主なので手元の負担は小さめです。
4. H7〜H10：機械を用意してから。

## いまできる作業（重くない）

| 作業 | 中身 |
| --- | --- |
| 仕様の文書 | `spec/README.md`（単位・並び・受け付けない入力・過去の失敗から入れた決まり） |
| 正解ベクトル（V3） | `spec/golden/*.json` と `tests/test_golden.py`（済み） |
| 入力の確かめ | NaN・無限大・`lo >= hi`・負のトルク上限を入口で弾く。条件数が悪い M で関節ごとのブレーキに切り替える |
| 短い安定性試験 | CI で数分：ランダムな状態で L1・L2・先読みが NaN を出さないこと、ダミーのエネルギーが保たれること |
| V0 を CI に | ruff の設定をリポジトリに入れ、CI で回す |

## 自分の PC の確かめ方（Windows）

PowerShell で：

```powershell
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
Get-PSDrive C
Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM
wsl --status
```

## 参考（公式の要件）

- ROS 2 Jazzy：https://docs.ros.org/en/jazzy/Releases/Release-Jazzy-Jalisco.html
- Unity 6：https://docs.unity3d.com/Manual/system-requirements.html
- JAX のインストール（GPU）：https://docs.jax.dev/en/latest/installation.html
- MuJoCo MJX：https://mujoco.readthedocs.io/en/stable/mjx.html
