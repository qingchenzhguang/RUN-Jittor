import jittor as jt


def get_w(prob_map):
    mask = (prob_map > 0.4) & (prob_map < 0.6)
    return jt.where(mask, jt.zeros_like(prob_map), jt.ones_like(prob_map))


def get_m_tilde(prob_map):
    prob_map = jt.where((prob_map > 0.1) & (prob_map < 0.4), jt.ones_like(prob_map) * 0.1, prob_map)
    prob_map = jt.where((prob_map > 0.6) & (prob_map < 0.9), jt.ones_like(prob_map) * 0.9, prob_map)
    return prob_map


def compute_formula(I, B_k_1, m_tilde_k, m_hat_k_1, m_tilde_k_1, m_k_1, s, mu, alpha):
    I_squared = I ** 2
    w = get_w(m_tilde_k + m_hat_k_1 - m_tilde_k_1)
    w_squared = w ** 2
    ones_matrix = jt.ones_like(I)
    L_s = ones_matrix
    denominator = I_squared + L_s + mu * ones_matrix + 1e-6
    result = (I_squared - I * B_k_1 + alpha * L_s * w_squared * (m_tilde_k + m_hat_k_1 - m_tilde_k_1) - s + mu * m_k_1) / denominator
    return result


class SparseModule(jt.nn.Module):
    def __init__(self, channel=32, layers=6):
        super(SparseModule, self).__init__()
        convs = [jt.nn.Conv2d(1, channel, kernel_size=3, padding=1, stride=1), jt.nn.ReLU()]
        for i in range(layers):
            convs.append(jt.nn.Conv2d(channel, channel, kernel_size=3, padding=1, stride=1))
            convs.append(jt.nn.ReLU())
        convs.append(jt.nn.Conv2d(channel, 1, kernel_size=3, padding=1, stride=1))
        self.convs = jt.nn.Sequential(*convs)
        self.alpha = jt.nn.Parameter(jt.array([0.1]))

    def execute(self, m_hat_k_1, m_tilde_k_1):
        w_m_hat_k_1 = get_w(m_hat_k_1)
        w_m_tilde_k_1 = get_w(m_tilde_k_1)
        x = w_m_hat_k_1 * m_hat_k_1 - w_m_tilde_k_1 * m_tilde_k_1
        s = self.convs(x)
        w_s = get_w(s)
        s = self.alpha * s * w_s
        return s


class SparsePipeline(jt.nn.Module):
    def __init__(self, channels=32, layers=6, alpha=0.01, L_s=0.5):
        super(SparsePipeline, self).__init__()
        self.channels = channels
        self.layers = layers
        self.alpha = alpha
        self.L_s = L_s
        self.mu = jt.nn.Parameter(jt.array([0.01]))
        self.sparse_module = SparseModule(channel=channels, layers=layers)

    def execute(self, I, B_k_1, m_k_1, m_hat_k_1, m_k_2):
        m_tilde_k_1 = get_m_tilde(m_k_2)
        m_tilde_k = get_m_tilde(m_k_1)
        s = self.sparse_module(m_hat_k_1, m_tilde_k_1)
        result = compute_formula(I=I, B_k_1=B_k_1, m_tilde_k=m_tilde_k, m_hat_k_1=m_hat_k_1, m_tilde_k_1=m_tilde_k_1, m_k_1=m_k_1, s=s, mu=self.mu, alpha=self.alpha)
        result = jt.mean(result, dim=1, keepdims=True)
        return result
