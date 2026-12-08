"""
配置文件
"""
import os


class Config:
    # ==================== 路径 ====================
    # 数据路径
    RAW_DIR = "/root/autodl-tmp/data/raw"
    RAW_DATA_PATH = os.path.join(RAW_DIR, "nmrmind_merged.jsonl")
    PROCESSED_DIR = "/root/autodl-tmp/data/processed"
    TRAIN_PATH = os.path.join(PROCESSED_DIR, "train.jsonl")
    VAL_PATH = os.path.join(PROCESSED_DIR, "val.jsonl")
    TEST_PATH = os.path.join(PROCESSED_DIR, "test.jsonl")

    # 输出路径
    CHECKPOINT_DIR = "checkpoint"
    OUTPUT_DIR = "output"
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pt")
    LOG_PATH = os.path.join(CHECKPOINT_DIR, "training_log.json")
    FINAL_ENCODER_PATH = os.path.join(OUTPUT_DIR, "nmr_encoder_final.pt")

    # 分子编码器预训练路径
    MOL_PRETRAIN_DIR = os.path.join(CHECKPOINT_DIR, "mol_pretrain")
    MOL_PRETRAIN_BEST_PATH = os.path.join(MOL_PRETRAIN_DIR, "best_mol_encoder.pt")
    MOL_PRETRAIN_LAST_PATH = os.path.join(MOL_PRETRAIN_DIR, "last_mol_encoder.pt")
    MOL_PRETRAIN_LOG_PATH = os.path.join(MOL_PRETRAIN_DIR, "pretrain_log.json")
    GRAPH_DECODER_PATH = os.path.join(MOL_PRETRAIN_DIR, "best_graph_decoder.pt")

    # ==================== 数据划分 ====================
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    RANDOM_SEED = 42

    # ==================== 模型参数 ====================
    # NMR 编码器
    D_MODEL = 256
    NHEAD = 4
    NUM_ENCODER_LAYERS = 2
    NUM_RBF_CENTERS = 128
    PROJ_DIM = 256

    # 分子编码器 (Graph Transformer)
    MOL_HIDDEN_DIM = 256
    MOL_NUM_LAYERS = 4
    MOL_NUM_HEADS = 8

    # ==================== 训练参数 ====================
    # 这里做了“最小侵入式稳定性修改”
    BATCH_SIZE = 64
    NUM_EPOCHS = 50

    # 原来是 3e-4，训练中后期明显发散；改小以稳定训练
    LEARNING_RATE = 1e-4

    WEIGHT_DECAY = 1e-5
    WARMUP_EPOCHS = 3
    GRAD_CLIP = 1.0

    # 原来是 0.07，logits 太尖锐，容易导致梯度爆炸
    TEMPERATURE = 0.1

    # 先固定 temperature，避免训练初期/中期进一步放大不稳定性
    LEARNABLE_TEMP = False

    # 原来是 0.3，整模态 dropout 会明显增加训练波动
    # 先关闭，等训练稳定后再逐步加回
    MODALITY_DROPOUT = 0.0

    # ==================== 分子编码器预训练参数 ====================
    # Diff-AE
    MOL_PRETRAIN_EPOCHS = 30
    MOL_PRETRAIN_LR = 1e-3
    MOL_PRETRAIN_BATCH_SIZE = 16
    MOL_PRETRAIN_ACCUMULATION = 16  # 有效 batch = 16×16=256

    # Diff-AE decoder
    DIFFAE_NUM_TIMESTEPS = 500
    DIFFAE_DECODER_HIDDEN_DIM = 128
    DIFFAE_DECODER_LAYERS = 2
    DIFFAE_DECODER_HEADS = 4
    DIFFAE_MAX_NODES = 40
    DIFFAE_NMRBridgeE_LOSS_WEIGHT = 1.0

    # GraphCL 增强参数
    MOL_PRETRAIN_TEMPERATURE = 0.2
    MOL_AUG_DROP_NODE_RATE = 0.1
    MOL_AUG_DROP_NMRBridgeE_RATE = 0.2
    MOL_AUG_MASK_NODE_RATE = 0.15

    # ==================== 其他 ====================
    DEVICE = "cuda"
    NUM_WORKERS = 0
    LOG_EVERY_STEPS = 50
        # ==================== NMR 自监督预训练 (NMR-MAE) ====================
    # 输出目录
    NMR_MAE_DIR = os.path.join(CHECKPOINT_DIR, "nmr_mae")
    NMR_MAE_BEST_MODEL_PATH = os.path.join(NMR_MAE_DIR, "best_nmr_mae.pt")
    NMR_MAE_LAST_MODEL_PATH = os.path.join(NMR_MAE_DIR, "last_nmr_mae.pt")
    NMR_MAE_BEST_ENCODER_PATH = os.path.join(NMR_MAE_DIR, "best_nmr_encoder.pt")
    NMR_MAE_LOG_PATH = os.path.join(NMR_MAE_DIR, "pretrain_log.json")

    # 模型参数
    NMR_MAE_D_MODEL = 256
    NMR_MAE_NHEAD = 4
    NMR_MAE_ENCODER_LAYERS = 8
    NMR_MAE_DECODER_LAYERS = 2
    NMR_MAE_NUM_RBF = 64
    NMR_MAE_MAX_TOKENS = 256
    NMR_MAE_MASK_RATIO = 0.5
    NMR_MAE_DROPOUT = 0.1

    # 损失权重
    NMR_MAE_LAMBDA_MASK = 1.0
    NMR_MAE_LAMBDA_RESTORE = 0.25
    NMR_MAE_LAMBDA_MODALITY = 0.5

    # 训练参数
    NMR_MAE_BATCH_SIZE = 128
    NMR_MAE_NUM_EPOCHS = 200
    NMR_MAE_LR = 1.5e-4
    NMR_MAE_WEIGHT_DECAY = 1e-5
    NMR_MAE_WARMUP_EPOCHS = 10
    NMR_MAE_GRAD_CLIP = 1.0