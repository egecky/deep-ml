import math

def softmax(scores: list[float]) -> list[float]:
    
    m = max(scores)
    numerators = [math.exp(x-m) for x in scores]
    denominator = sum(numerators)

    return [x/denominator for x in numerators]
