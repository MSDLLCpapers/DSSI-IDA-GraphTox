from .data_fd import build_loader_fd
from .data_fd_multiRes import  build_loader_fd_multiRes_graph, build_loader_fd_multiRes
from .data_finetune import build_loader_finetune

def build_loader(config, logger, is_pretrain,is_multiRes=False):
    if is_pretrain:
        if  config.DEV.PRED_FEAT == 'GraphTox':
            return build_loader_fd_multiRes_graph(config, logger)
        elif  config.DEV.PRED_FEAT == 'RA_multiRes': # using resolution aware foundation model without graph
            return build_loader_fd_multiRes(config, logger)
        elif config.DEV.PRED_FEAT == 'uni_mixres':
            return build_loader_fd(config, logger)
        elif config.DEV.PRED_FEAT == 'univ2_mixres':
            return build_loader_fd(config, logger)
        elif config.DEV.PRED_FEAT == 'uni_graph':
            return build_loader_fd_multiRes_graph(config, logger)
        elif config.DEV.PRED_FEAT == 'univ2_graph':
            return build_loader_fd_multiRes_graph(config, logger)
        else:
            return build_loader_fd(config, logger) # single resolution
    else:
        return build_loader_finetune(config, logger)