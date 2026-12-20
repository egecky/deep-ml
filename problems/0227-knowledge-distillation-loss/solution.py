import numpy as np

def distillation_loss(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float = 1.0
) -> float:
    """
    Compute knowledge distillation loss.
    
    L = T^2 * KL(softmax(teacher/T) || softmax(student/T))
    
    Args:
        student_logits: Logits from student model
        teacher_logits: Logits from teacher model
        temperature: Softmax temperature
        
    Returns:
        Distillation loss value
    """
    def stable_logsoftmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        m = np.max(logits, axis=-1, keepdims=True)
        safe_m = np.where(np.isfinite(m), m, np.zeros_like(m))
        shifted = logits - safe_m

        return shifted/temperature - np.log(np.sum(np.exp(shifted/temperature), axis=-1, keepdims=True))

    log_probs_t = stable_logsoftmax(teacher_logits, temperature)
    log_probs_s = stable_logsoftmax(student_logits, temperature)

    probs_t = np.exp(log_probs_t)    
    KL = np.mean(np.sum(probs_t * (log_probs_t - log_probs_s), axis=-1))

    return float(temperature**2 * KL)