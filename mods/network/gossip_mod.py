"""Selectable Gossip propagation Mod."""
from core.config import PropagationModel
from mod_system.mod_api import ModMetadata, PropagationModAPI


class GossipPropagationMod(PropagationModAPI):
    def get_metadata(self):
        return ModMetadata("gossip_propagation", "Gossip Propagation", "1.0.0", "Consensus Simulator Team", "Random fan-out propagation")

    def broadcast_message(self, msg, network_layer):
        network_layer.broadcast_with_model(msg, PropagationModel.GOSSIP)
