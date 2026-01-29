import torch 


class KLDivergenceLossExplicit(nn.Module):
    def __init__(self, temperature=1.0, eps=1e-8):
        super(KLDivergenceLossExplicit, self).__init__()
        self.temperature = temperature
        self.eps = eps
    
    def forward(self, y_true, l_pred, distance_type='l2'):
        """
        Explicit implementation with double loops (for clarity)
        """
        batch_size = y_true.shape[0]
        
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(-1)
        if l_pred.dim() == 1:
            l_pred = l_pred.unsqueeze(-1)
        
        # Pre-compute all pairwise distances
        if distance_type == 'l2':
            d_y = torch.cdist(y_true, y_true, p=2)
            d_l = torch.cdist(l_pred, l_pred, p=2)
        elif distance_type == 'l1':
            d_y = torch.cdist(y_true, y_true, p=1)
            d_l = torch.cdist(l_pred, l_pred, p=1)
        
        # Compute normalization constants
        exp_neg_d_y = torch.exp(-d_y / self.temperature)
        exp_neg_d_l = torch.exp(-d_l / self.temperature)
        
        Z_y = torch.sum(exp_neg_d_y)  # Normalization for p_ij
        Z_l = torch.sum(exp_neg_d_l)  # Normalization for q_ij
        
        # Compute KL divergence
        kl_loss = 0.0
        for i in range(batch_size):
            for j in range(batch_size):
                p_ij = exp_neg_d_y[i, j] / Z_y
                q_ij = exp_neg_d_l[i, j] / Z_l
                
                # Add epsilon to prevent log(0)
                p_ij = p_ij + self.eps
                q_ij = q_ij + self.eps
                
                kl_loss += p_ij * torch.log(p_ij / q_ij)
        
        return kl_loss
    


class OrdinalEmbeddingLoss(nn.Module):
    def __init__(self, distance_function=None):
        """
        Ordinal Embedding Loss: L_OE = -1/(m(m-1)) * sum_i sum_{j≠i} d(i,j) * ||c^i - c^j||_2^2
        
        Args:
            distance_function: Custom function to compute d(i,j). If None, uses label distance.
        """
        super(OrdinalEmbeddingLoss, self).__init__()
        self.distance_function = distance_function
    
    def compute_label_distance(self, labels):
        """
        Compute pairwise label distances d(i,j)
        
        Args:
            labels: tensor of shape (batch_size,) or (batch_size, 1)
        
        Returns:
            distance_matrix: tensor of shape (batch_size, batch_size)
        """
        if labels.dim() == 1:
            labels = labels.unsqueeze(-1)
        
        # Compute pairwise absolute differences |y_i - y_j|
        distance_matrix = torch.cdist(labels, labels, p=1)  # L1 distance for labels
        
        return distance_matrix
    
    def forward(self, labels, features):
        """
        Compute Ordinal Embedding Loss
        
        Args:
            labels: ground truth labels, shape (batch_size,) or (batch_size, 1)
            features: feature representations c^i, shape (batch_size, feature_dim)
        
        Returns:
            oe_loss: scalar ordinal embedding loss
        """
        batch_size = labels.shape[0]
        m = batch_size
        
        # Compute label distances d(i,j)
        if self.distance_function is not None:
            d_matrix = self.distance_function(labels)
        else:
            d_matrix = self.compute_label_distance(labels)
        
        # Compute feature distances ||c^i - c^j||_2^2
        # features: (batch_size, feature_dim)
        feature_diff = features.unsqueeze(1) - features.unsqueeze(0)  # (batch_size, batch_size, feature_dim)
        feature_distances_sq = torch.sum(feature_diff ** 2, dim=2)  # (batch_size, batch_size)
        
        # Create mask to exclude diagonal elements (j ≠ i)
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
        
        # Apply mask to both matrices
        d_matrix_masked = d_matrix * mask.float()
        feature_distances_masked = feature_distances_sq * mask.float()
        
        # Compute the double summation: sum_i sum_{j≠i} d(i,j) * ||c^i - c^j||_2^2
        pairwise_products = d_matrix_masked * feature_distances_masked
        total_sum = torch.sum(pairwise_products)
        
        # Apply normalization: -1/(m(m-1))
        normalization = m * (m - 1)
        oe_loss = -total_sum / normalization
        
        return oe_loss
