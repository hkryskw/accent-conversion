#!/bin/bash
# Vocoder training setup: ParallelWaveGAN on JVS, matching the ESPnet JSUT FS2 mel
# frontend (24 kHz, n_fft 2048, win 1200, hop 300, 80 mels, fmin 80, fmax 7600).
set -u
OUT=/mnt/d/自研模型/accent-conversion/dataset/pwg_jvs
EXP=/mnt/d/自研模型/accent-conversion/checkpoints/pwg_jvs
mkdir -p "$EXP"
if [ -d "$OUT/train" ] && [ ! -d "$OUT/train_nodev" ]; then
  mv "$OUT/train" "$OUT/train_nodev"
fi
echo "train files: $(ls "$OUT/train_nodev" | wc -l)   dev files: $(ls "$OUT/dev" | wc -l)"

cat > "$EXP/config.yaml" <<'EOF'
sampling_rate: 24000
fft_size: 2048
hop_size: 300
win_length: 1200
window: "hann"
num_mels: 80
fmin: 80
fmax: 7600
global_gain_scale: 1.0
trim_silence: false
trim_threshold_in_db: 60
trim_frame_size: 2048
trim_hop_size: 512
format: "hdf5"

generator_params:
    in_channels: 1
    out_channels: 1
    kernel_size: 3
    layers: 30
    stacks: 3
    residual_channels: 64
    gate_channels: 128
    skip_channels: 64
    aux_channels: 80
    aux_context_window: 2
    dropout: 0.0
    use_weight_norm: true
    upsample_net: "ConvInUpsampleNetwork"
    upsample_params:
        upsample_scales: [5, 5, 4, 3]

discriminator_params:
    in_channels: 1
    out_channels: 1
    kernel_size: 3
    layers: 10
    conv_channels: 64
    bias: true
    use_weight_norm: true
    nonlinear_activation: "LeakyReLU"
    nonlinear_activation_params:
        negative_slope: 0.2

stft_loss_params:
    fft_sizes: [1024, 2048, 512]
    hop_sizes: [120, 240, 50]
    win_lengths: [600, 1200, 240]
    window: "hann_window"

lambda_adv: 4.0

batch_size: 8
batch_max_steps: 24000
pin_memory: true
num_workers: 4
remove_short_samples: true
allow_cache: true

generator_optimizer_params:
    lr: 0.0001
    eps: 1.0e-6
    weight_decay: 0.0
generator_scheduler_params:
    step_size: 100000
    gamma: 0.5
generator_grad_norm: 10
discriminator_optimizer_params:
    lr: 0.00005
    eps: 1.0e-6
    weight_decay: 0.0
discriminator_scheduler_params:
    step_size: 100000
    gamma: 0.5
discriminator_grad_norm: 1

discriminator_train_start_steps: 50000
train_max_steps: 200000
save_interval_steps: 5000
eval_interval_steps: 1000
log_interval_steps: 100

num_save_intermediate_results: 2
EOF
echo "config written to $EXP/config.yaml"

echo "=== launching training ==="
cd /mnt/d/自研模型/accent-conversion
nohup /root/espnet-env/bin/python -m parallel_wavegan.bin.train \
  --config "$EXP/config.yaml" --train-dumpdir "$OUT" --dev-dumpdir "$OUT" \
  --outdir "$EXP" > "$EXP/train.log" 2>&1 &
sleep 20
tail -5 "$EXP/train.log"
