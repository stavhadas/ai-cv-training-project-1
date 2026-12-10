def apply_probe(model) -> int:
    """
    freeze every parameter except those of model.get_classifier()
    return the number of trainable parameters and log it
    """
    # Compare by identity: `param in <tensors>` would fall back to an elementwise == and raise.
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    for param in model.parameters():
        param.requires_grad = id(param) in head_ids

    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"probe: {num_trainable} trainable parameters")
    return num_trainable


def set_probe_mode(model):
    """
    after model.train, put every module except the classifier back in eval
    """
    model.eval()  # recursive: BatchNorm statistics and dropout stay as pretrained
    model.get_classifier().train()  # then only the head back to train mode
