import numpy as np
import torch
import math

class MCTSNode:
    def __init__(self, board, player, parent=None, move=None):
        self.board = board
        self.player = player  # Current player to move
        self.parent = parent
        self.move = move
        self.children = {}
        self.visits = 0
        self.value = 0  # Sum of rewards
        self.prior = 0  # Probability from policy head

    def is_expanded(self):
        return len(self.children) > 0

    def expand(self, policy_probs, legal_moves):
        for move_idx, prob in enumerate(policy_probs):
            if move_idx in legal_moves:
                move = (move_idx // 19, move_idx % 19)
                new_board = self.board.copy()
                new_board[move] = self.player
                self.children[move_idx] = MCTSNode(new_board, 3 - self.player, parent=self, move=move_idx)
                self.children[move_idx].prior = prob

    def get_ucb(self, c_puct=1.0):
        if self.visits == 0:
            return float('inf')
        # UCB = Q + U, where U = c_puct * P * sqrt(N_parent) / (1 + N_child)
        u = c_puct * self.prior * math.sqrt(self.parent.visits) / (1 + self.visits)
        return (self.value / self.visits) + u

class MCTS:
    def __init__(self, model, device, num_simulations=100):
        self.model = model
        self.device = device
        self.num_simulations = num_simulations

    def run(self, root_board, current_player):
        root = MCTSNode(root_board, current_player)
        
        for _ in range(self.num_simulations):
            node = root
            # 1. Selection
            while node.is_expanded():
                node = max(node.children.values(), key=lambda n: n.get_ucb())
            
            # 2. Expansion & Evaluation
            # Prepare input for model
            input_tensor = self._prepare_input(node.board, node.player)
            with torch.no_grad():
                policy_out, _ = self.model(torch.tensor(input_tensor).to(self.device))
                policy_probs = torch.softmax(policy_out, dim=1).cpu().numpy()[0]
            
            legal_moves = np.where(node.board.flatten() == 0)[0]
            node.expand(policy_probs, legal_moves)
            
            # 3. Simulation (Rollout) - Using value head instead of full random rollout
            # For simplicity, we directly use value_head if available, otherwise 0
            # Assuming model has value_head as in the class definition
            if hasattr(self.model, 'value_head'):
                value = self.model.value_head(self.model.start_conv(torch.tensor(input_tensor).to(self.device))).item()
            else:
                value = 0
                
            # 4. Backpropagation
            self._backpropagate(node, value)
            
        # Return best move based on visits
        return max(root.children.items(), key=lambda item: item[1].visits)[0]

    def _prepare_input(self, board, player):
        input_tensor = np.zeros((1, 3, 19, 19), dtype=np.float32)
        opp_player = 3 - player
        input_tensor[0, 0][board == player] = 1.0
        input_tensor[0, 1][board == opp_player] = 1.0
        input_tensor[0, 2][:] = 1.0
        return input_tensor

    def _backpropagate(self, node, value):
        while node is not None:
            node.visits += 1
            node.value += value
            value = -value  # Alternating perspective
            node = node.parent
