# from .MLP import MLP
from .model import our_model
from .DLinear import Model as DLinear


__model_factory = {
    'our':our_model,
    'DLinear':DLinear,
}

def init_model(name, args):
    if name not in __model_factory.keys():
        raise KeyError("Invalid dataset, got '{}', but expected to be one of {}".format(name, __model_factory.keys()))
    return __model_factory[name](args)

def enable_dropout(model):
    """ Function to enable the dropout layers during test-time """
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()