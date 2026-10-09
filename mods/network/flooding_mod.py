"""Selectable flooding propagation Mod."""
from core.config import PropagationModel
from mod_system.mod_api import ModMetadata, PropagationModAPI


class FloodingPropagationMod(PropagationModAPI):
    def get_metadata(self):
        return ModMetadata("flooding_propagation", "Flooding Propagation", "1.0.0", "Consensus Simulator Team", "Duplicate-suppressed flooding")

    def broadcast_message(self, msg, network_layer):
        network_layer.broadcast_with_model(msg, PropagationModel.FLOODING)
