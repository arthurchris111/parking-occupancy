"""Dataset preparation, training and evaluation.

Modules:
    pklot      - read PKLot XML annotations and crop labelled spaces
    cnrpark    - read CNRPark+EXT label files (external test set)
    splits     - leakage-safe train/val/test splitting by acquisition date
    manifest   - read/write the CSV that lists every crop, its label and split
    dataset    - PyTorch Dataset + DataLoader construction (augmentation on train only)
    metrics    - accuracy, precision, recall, F1, confusion matrix
    engine     - one pass over a DataLoader (train or eval)
    trainer    - full training loop with transfer-learning stages and early stopping
    evaluation - evaluate saved checkpoints and write reports
    utils      - logging, seeding, device selection
"""
