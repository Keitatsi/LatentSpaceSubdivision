# 上下動円柱後流の FOM・POD–Galerkin・LSS 比較

コマンドは `LatentSpaceSubdivision` のルートディレクトリで実行する。教師と参照解は `Hayashi261208.zip` の FOM で生成する。LSS の学習には公開版の 2D CNN オートエンコーダー、LSTM、分割損失を使う。

## 環境の準備

Linux x86-64 の CPython 3.7 を使う。次の環境は CPU 向け。既存 LSS が使う TensorFlow 1.x と Keras の版を固定し、LatentSpacePhysics は `.venv` 内に配置する。煙の積分には ZIP の NumPy ソルバーを使うため、Mantaflow と PhiFlow のインストールは不要。 [TensorFlow 1.15.5 の配布ファイル](https://pypi.org/project/tensorflow/1.15.5/#files) · [LatentSpacePhysics](https://github.com/wiewel/LatentSpacePhysics)

```bash
python3.7 -m venv .venv/hayashi
source .venv/hayashi/bin/activate
python -m pip install -r hayashi/requirements-lss.txt
git clone https://github.com/wiewel/LatentSpacePhysics.git .venv/hayashi/LatentSpacePhysics &&
  git -C .venv/hayashi/LatentSpacePhysics checkout --detach 82a44dbf28718a81b839c05c44554d431f8bb8ac
export PYTHONPATH="$PWD/.venv/hayashi:$PWD/.venv/hayashi/LatentSpacePhysics/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
```

## 比較の実行

データ作成は FOM を6軌道分実行する。`data/hayashi_cylinder` は新規の出力先を指定する。学習と予測の既定デバイスは CPU。

```bash
# 1. 教師データ、PODスナップショット、テストのFOM参照解を生成
python -m hayashi.experiment prepare data/hayashi_cylinder --stride 10 --history-frames 2

# 2. 学習軌道からPOD基底・Galerkin演算子を構築し、テスト条件を予測
python -m hayashi.experiment pod data/hayashi_cylinder

# 3. LSSを学習し、検証損失が最小の重みを保存
python -m hayashi.lss train data/hayashi_cylinder log/hayashi_lss --epochs 20

# 4. 同じ重みでVelとVelDenを予測
python -m hayashi.lss predict data/hayashi_cylinder log/hayashi_lss data/hayashi_cylinder/lss_vel.npz --mode vel
python -m hayashi.lss predict data/hayashi_cylinder log/hayashi_lss data/hayashi_cylinder/lss_velden.npz --mode velden

# 5. 同一時刻の誤差・計算時間と比較GIFを生成
python -m hayashi.compare data/hayashi_cylinder \
  data/hayashi_cylinder/lss_vel.npz data/hayashi_cylinder/lss_velden.npz \
  --output data/hayashi_cylinder/comparison --gif
```

`--stride 1` で FOM と同じ刻みの教師を作成できる。既定の `--stride 10` では LSS の予測間隔は5、FOM と POD の積分刻みは0.5。比較フレームは全手法で `t=5050, 5100, …, 12500` の150枚。`--window` を2より大きくする場合は、データ作成の `--history-frames` も増やす。学習時の `--frames` は履歴と予測対象を合わせた長さで、既定は6。

既定は直接速度を出力する。`train` に `--curl` を指定すると流れ関数から速度をデコードする。同じ速度・濃度入力で分割損失の効果を見るには、新しいチェックポイントディレクトリに `--split 0` で学習して `--mode velden` で予測し、その NPZ を `hayashi.compare` の引数に加える。

## decmo の H100 または adam の H200 で比較する

NAS の既存環境 `.venv/hayashi-h200` に入っている Python 3.8、NVIDIA TensorFlow 1.15、CUDA 12.1 のパッケージを使う。CuPy とその依存パッケージ `fastrlock` は Python 3.8 用のホイールをインストールする。以下は decmo の GPU 0 の例。`nvidia-smi` の GPU 番号から UUID を取得し、その1台を選ぶ。すでに `CUDA_VISIBLE_DEVICES` で1台が割り当てられている環境では、その設定で `gpu_id=0` を使う。 [CuPy 12.3.0](https://pypi.org/project/cupy-cuda12x/12.3.0/#files) · [fastrlock 0.8.3](https://pypi.org/project/fastrlock/0.8.3/#files)

```bash
cd /workspace/nas/LatentSpaceSubdivision
hayashi_env="$PWD/.venv/hayashi-h200"
export PATH="$hayashi_env/bin:$PATH"
export PYTHONPATH="$hayashi_env:$hayashi_env/LatentSpacePhysics/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia_libs=$(find "$hayashi_env/lib/python3.8/site-packages/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | paste -sd ':' -)
export LD_LIBRARY_PATH="$nvidia_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MPLBACKEND=Agg

python --version
python -m pip install --only-binary=:all: -r hayashi/requirements-gpu.txt
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv

gpu_id=0
dataset=data/hayashi_cylinder_h100
checkpoint=log/hayashi_decmo_h100

gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) &&
export CUDA_VISIBLE_DEVICES="$gpu_uuid" &&
python -u -m hayashi.experiment check-gpu --gpu-id "$gpu_id" &&
TF_FORCE_GPU_ALLOW_GROWTH=true python -c 'import tensorflow as tf; assert tf.test.is_gpu_available(cuda_only=True); print(tf.__version__)'
```

`check-gpu` で圧力・速度・濃度・マスクの5ステップ、POD の SVD と縮約系の線形ソルバーを確認する。TensorFlow が GPU を認識したら、同じターミナルで続ける。`dataset` と `checkpoint` には新規のディレクトリを指定する。

```bash
python -u -m hayashi.experiment prepare "$dataset" --gpu-id "$gpu_id" --stride 10 --history-frames 2 &&
python -u -m hayashi.experiment pod "$dataset" --gpu-id "$gpu_id" &&
python -u -m hayashi.lss train "$dataset" "$checkpoint" --gpu-id "$gpu_id" --epochs 20 &&
python -u -m hayashi.lss predict "$dataset" "$checkpoint" "$dataset/lss_vel.npz" \
  --gpu-id "$gpu_id" --gpu-physics --mode vel &&
python -u -m hayashi.lss predict "$dataset" "$checkpoint" "$dataset/lss_velden.npz" \
  --gpu-id "$gpu_id" --gpu-physics --mode velden &&
python -m hayashi.compare "$dataset" "$dataset/lss_vel.npz" "$dataset/lss_velden.npz" \
  --output "$dataset/comparison" --gif
```

FOM の時間積分、POD の SVD・Galerkin 演算子・IBM テーブル・速度再構成と時間積分、Vel の煙の時間積分を CuPy で実行する。LSS のネットワークの学習と予測には TensorFlow を使う。LSS 予測の `--gpu-physics` は配列の正規化・復元・マスク計算と Vel の煙の積分も CUDA に載せる。`timing.json` の `array_backend` は4手法とも `cupy`、`smoke_backend` は VelDen が `network`、他の3手法が `cupy` になる。

オンライン時間には GPU の処理完了までの待機と、旧 Keras API が必要とする NumPy 配列との転送を含める。FOM の初期履歴、POD の前処理、LSS 学習、ファイル保存、誤差集計、描画はオンライン時間の計測外。円柱の既知の運動から時刻ごとの制御量を求める処理、学習データの読み込みとバッチ生成、誤差集計・描画は CPU で行う。

## 既存の実験で流速計算時間を測る

decmo の GPU 0 を選んだ同じターミナルで、既存のデータセットと学習済み重みを指定する。再計測コマンド1本で、結果をターミナルと `comparison/velocity_timing.json` に出力する。従来の煙込みの時間は `comparison/timing.json` にある。

```bash
python -u -m hayashi.benchmark_velocity data/hayashi_cylinder_h100 log/hayashi_decmo_h100 --gpu-id 0
```

全手法で、既存データセットの同じテスト区間（既定は `t=5000` から `t=12500`）の秒数を計測する。`velocity_speedup_vs_fom` は FOM の `velocity_seconds` を各手法の `velocity_seconds` で割った値。

| 手法 | 流速計算時間の範囲 |
| --- | --- |
| FOM | 速度・圧力の時間積分。圧力の初期状態を再現するためテスト軌道を時刻0から進め、比較開始時刻から計測する。 |
| POD–Galerkin | 縮約係数の積分と各ステップの格子速度の再構成。`coefficients_seconds` と `coefficients_speedup_vs_fom` は元のZIPに合わせて係数の積分だけを別走行で計測した値。 |
| LSS Vel | 元の予測手順を再実行する。将来の予測に必要な煙の積分・再エンコードも実行し、その区間の時間 `smoke_feedback_seconds` を総時間から差し引く。 |
| LSS VelDen | 同じデコーダーから速度と濃度が同時に出るため、速度を得るまでの時間にはネットワークの共同推論が入る。 |

POD 基底・Galerkin 演算子・学習済み重み・初期履歴を再利用する。再計測は FOM のテスト軌道、POD の時間積分、LSS の予測だけを実行し、既存の予測ファイルや誤差集計はそのまま参照できる。

Mac の CPU で FOM と POD–Galerkin を短時間計測する場合は、チェックポイントを省略し、`--steps` で比較区間の先頭だけを指定する。以下は `t=5000` から `t=5500` までの1000ステップを計測する例。圧力を復元するための FOM の冒頭から比較開始時刻までの積分は計測外。

```bash
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  python3 -u -m hayashi.benchmark_velocity data/hayashi_cylinder --steps 1000 \
  --output data/hayashi_cylinder/comparison/velocity_timing_mac_cpu_1000.json
```

## 実験条件と出力

- 学習4軌道と検証1軌道は初期位相と乱数シードを変更し、既定の円柱運動とシードはテスト用に確保する。`manifest.json` に各条件を記録する。POD の200スナップショットと LSS の正規化スケールは学習軌道から求める。学習・検証の窓は軌道単位で分ける。
- `v/` と `d/` は同じ FOM ステップの速度、濃度、制御量 `(Yc, dYc/dt)` を保存する。`d/` の `x` は学習濃度の最大値で割った値。`d_range.txt` に物理単位のスケールを記録する。LSS 用の配列は読込時に Y 方向の行順を反転し、予測の保存時には ZIP の座標順に戻す。
- FOM と POD の煙は `t=5000` の濃度ゼロから、各 FOM 刻みの終点速度、マスク、煙源を使って同じ `smoke_step` で積分する。Vel は各 LSS 予測区間の終点の予測速度を保持し、マスクと煙源を各物理刻みで更新する。積分後の濃度を再エンコードし、密度に対応する潜在成分を差し替える。VelDen はネットワークの濃度出力をそのまま保存する。
- `history.npz` はテスト軌道の初期履歴。POD は `t=5000` の速度から初期化し、LSS は既定で `t=4995, 5000` を使う。以降の LSS は自身の予測と既知の円柱運動で進み、FOM の将来フレームは評価に使う。速度への境界補正と圧力射影は適用していない。
- `fom.npz`、`pod.npz` と LSS の各 NPZ には、物理単位の速度・濃度・渦度、円柱マスクと剛体情報、ステップと時刻を保存する。`metrics.csv` は全流体域と後流域（`x > Xc + R`）の相対速度 L² 誤差、渦度と煙の RMSE、内部格子点の発散 RMS を含む。壁速度残差は円柱内側の厚さ2格子分の帯、外部境界残差は ZIP の境界条件適用前後の差を測る。
- `timing.json` には同じ比較窓のオンライン秒数と物理時間1単位あたりの秒数を記録する。煙の更新、POD の速度再構成、Vel の潜在成分差し替えを含む。保存、誤差計算、描画は計測外。POD 構築、IBM テーブル、LSS 学習、LSS 初期履歴の符号化は別項目に記録する。速度を比較するときは全手法を同じマシンとスレッド設定で実行する。

## ZIP の元の比較を再現

次のコマンドは ZIP の既定と同じ単一軌道の手順。出力先は `hayashi/data/` と `hayashi/outputs/`。既定の `05` は保存区間の終点速度で煙を後処理する。

```bash
python hayashi/scripts/01_run_fom_save_dataset.py
python hayashi/scripts/02_build_pod_galerkin_data.py
python hayashi/scripts/03_run_rom_save_trajectory.py
python hayashi/scripts/04_make_comparison_gif.py
python hayashi/scripts/05_solve_smoke.py
```
