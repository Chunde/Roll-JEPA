import torch.nn.functional as F


def elementwise_loss(prediction, target, loss_type):
    prediction = prediction.float()
    target = target.float()
    if loss_type == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    if loss_type in ("l2", "mse"):
        return F.mse_loss(prediction, target, reduction="none")
    raise ValueError(f"Unsupported regression loss: {loss_type}")


def action_regression_loss(
    prediction, target, mask, loss_type, use_action_mask, gripper_loss_weight=1.0
):
    gripper_loss_weight = float(gripper_loss_weight)
    if not 0.0 <= gripper_loss_weight < float("inf"):
        raise ValueError("training.gripper_loss_weight must be finite and non-negative")
    errors = elementwise_loss(prediction, target, loss_type)
    if gripper_loss_weight == 1.0:
        per_timestep = errors.mean(dim=2)
    else:
        if prediction.shape[-1] != 14:
            raise ValueError("Gripper weighting requires 14D RoboTwin actions")
        weights = prediction.new_ones(14, dtype=errors.dtype)
        weights[[6, 13]] = gripper_loss_weight
        per_timestep = (errors * weights).sum(dim=2) / weights.sum()
    if use_action_mask:
        mask = mask.float()
        return (per_timestep * mask).sum() / mask.sum().clamp_min(1.0)
    return per_timestep.mean()


def feature_regression_loss(prediction, target, mask, loss_type):
    per_sample = elementwise_loss(prediction, target, loss_type).mean(dim=1)
    mask = mask.float()
    return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)


def jepa_action_loss(model, batch, config):
    device = model.action_min.device
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    future_pixel_values = batch["future_pixel_values"].to(device, non_blocking=True)
    state = future_state = None
    if model.use_proprio:
        state = batch["state"].to(device, non_blocking=True)
        future_state = batch["future_state"].to(device, non_blocking=True)
    task_ids = batch["task_id"].to(device, non_blocking=True)
    actions = model.normalize_action(batch["action_sequence"].to(device))
    next_actions = model.normalize_action(batch["next_action_sequence"].to(device))

    features_t = model.encode(pixel_values)
    features_future = model.encode(future_pixel_values)
    predictions_t = model.predict(features_t, state, task_ids, actions)
    next_action_prediction = model.predict_action(features_future, future_state, task_ids)

    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    gripper_weight = config.training.get("gripper_loss_weight", 1.0)
    current_action_loss = action_regression_loss(
        predictions_t["action"], actions, batch["action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    next_action_loss = action_regression_loss(
        next_action_prediction, next_actions, batch["next_action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    future_feature_loss = feature_regression_loss(
        predictions_t["future_features"],
        features_future,
        batch["future_observation_mask"].to(device),
        config.training.future_feature_loss,
    )
    total_loss = (
        current_action_loss
        + config.training.lambda_next_action * next_action_loss
        + config.training.lambda_future_feature * future_feature_loss
    )
    return total_loss, {
        "current_action_loss": current_action_loss.detach(),
        "next_action_loss": next_action_loss.detach(),
        "future_feature_loss": future_feature_loss.detach(),
    }
