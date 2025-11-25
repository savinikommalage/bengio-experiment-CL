from dataclasses import dataclass

@dataclass
class ExperimentConfig:
  
    # datatset root directory structure:
    #   data_root/
    #       BasicShapes/
    #           train/
    #           val/
    #           test/
    #       GeomShapes/
    #           train/
    #           val/
    #           test/
    data_root: str = r"/absolute/path/to/shape_curriculum_dataset"  # TODO: set this to your dataset path

    #train

    img_size: int = 32
    batch_size: int = 64
    epochs: int = 265
    num_workers: int = 2

    #hyperparameters

    # 1. perceptron 
    # 2. mlp3

    model_type: str = "perceptron"

    # for MLP3
    hidden_size: int = 512          # size of hidden layers
    num_hidden_layers: int = 3      # number of hidden layers 


    learning_rate: float = 1e-3     
    optimizer: str = "adam"         

    
    # "baseline"   : always GeomShapes/train
    # "curriculum" : BasicShapes/train then GeomShapes/train
    # "anti"       : GeomShapes/train then BasicShapes/train

    regime: str = "baseline"
    switch_epoch: int = 128      


    # Run control:
    # If True  → run all regimes in regimes_to_run and compare.
    # If False → run only 'regime' above.
    
    run_all_regimes: bool = False
    regimes_to_run: tuple = ("baseline", "curriculum", "anti")

    output_root: str = "outputs"    
