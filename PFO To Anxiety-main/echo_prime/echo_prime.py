import torch
import torchvision


class MultimodalRegressorHead(torch.nn.Module):
    """
    Multimodal regression head for PFO anxiety score prediction.
    """
    def __init__(self, emb_dim=512, cov_dim=15, img_hidden=128, cov_hidden=64, head_hidden=128):
        super().__init__()
        self.branch = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, img_hidden),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(img_hidden),
        )
        self.cov_branch = torch.nn.Sequential(
            torch.nn.Linear(cov_dim, cov_hidden),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(cov_hidden),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(img_hidden + cov_hidden, head_hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(head_hidden, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, emb, cov):
        emb = emb.squeeze()
        cov = cov.squeeze()

        if len(emb.shape) == 1:
            emb = emb.unsqueeze(0)
        if len(cov.shape) == 1:
            cov = cov.unsqueeze(0)

        feat_emb = self.branch(emb)
        feat_cov = self.cov_branch(cov)

        fused = torch.cat([feat_emb, feat_cov], dim=1)
        return self.head(fused)


class UnimodalRegressorHead(torch.nn.Module):
    """
    Unimodal regression head for PFO anxiety score prediction.
    """
    def __init__(self, emb_dim=512):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(emb_dim, 64),
            torch.nn.BatchNorm1d(64),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x):
        x = x.squeeze()
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        return self.fc(x)


class EchoPrimeMultimodal:
    """
    Multimodal EchoPrime model for PFO-related anxiety score prediction.
    Combines video embeddings with patient covariates.
    """

    def __init__(self, device, model_weight):
        self.device: str = device
        self.encoder: torch.nn.Module = torchvision.models.video.mvit_v2_s()
        self.encoder.head[-1] = torch.nn.Linear(
            self.encoder.head[-1].in_features, 512)
        checkpoint = torch.load(r"model_data/echo_prime_encoder.pt",
                                map_location="cpu", weights_only=False)
        self.encoder.load_state_dict(checkpoint)
        self.encoder.eval()
        self.encoder.to(device)

        self.decoder = MultimodalRegressorHead()
        weight_data = torch.load(
            model_weight, map_location='cpu', weights_only=False)
        self.decoder.load_state_dict(weight_data)
        self.decoder.to(self.device)
        self.decoder.eval()

    @torch.no_grad()
    def __call__(self, video, covariates):
        """
        Predict PFO-related anxiety score.

        Args:
            video: Video frames
            covariates: Patient covariates

        Returns:
            Predicted anxiety score
        """
        video = video.to(self.device)
        covariates = covariates.to(self.device)

        emb = self.encoder(video)
        score = self.decoder(emb, covariates).squeeze()
        return score


class EchoPrimeUnimodal:
    """
    Unimodal EchoPrime model for PFO-related anxiety score prediction.
    Uses video embeddings only.
    """

    def __init__(self, device, model_weight):
        self.device: str = device
        self.encoder: torch.nn.Module = torchvision.models.video.mvit_v2_s()
        self.encoder.head[-1] = torch.nn.Linear(
            self.encoder.head[-1].in_features, 512)
        checkpoint = torch.load(r"model_data/echo_prime_encoder.pt",
                                map_location="cpu", weights_only=False)
        self.encoder.load_state_dict(checkpoint)
        self.encoder.eval()
        self.encoder.to(device)

        self.decoder = UnimodalRegressorHead()
        weight_data = torch.load(
            model_weight, map_location='cpu', weights_only=False)
        state_dict = weight_data["model"] if "model" in weight_data else weight_data
        self.decoder.load_state_dict(state_dict, strict=False)
        self.decoder.to(self.device)
        self.decoder.eval()

    @torch.no_grad()
    def __call__(self, video):
        """
        Predict PFO-related anxiety score.

        Args:
            video: Video frames

        Returns:
            Predicted anxiety score
        """
        video = video.to(self.device)
        emb = self.encoder(video)
        score = self.decoder(emb).squeeze()
        return score
