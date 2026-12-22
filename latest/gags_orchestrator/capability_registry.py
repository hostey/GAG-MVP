"""Explicit capability contracts; planned work is not executed work."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Capability:
    key: str
    title: str
    lane: str
    requirement: str
    dependencies: tuple = ()

REGISTRY = (
    Capability('technical','Technical validation','GAGS','External functional tests'),
    Capability('security','Security assessment','GAGS','Authorized scope and external testing'),
    Capability('binary_classifier','Binary prediction evaluation','GAGS','Compatible labelled predictions'),
    Capability('uncertainty','Statistical safeguards','GAGS','Adequate subgroup and class support',('binary_classifier',)),
    Capability('hardware','Physical hardware validation','GAGS','Physical test evidence'),
    Capability('market','Market evidence','Hi2e','Version-linked market evidence'),
    Capability('financial','Financial viability','Hi2e','Version-linked financial evidence'),
    Capability('commercial_retrieval','Historical commercial reports','Hi2e','Saved workspace reports'),
    Capability('assurance','Independent assurance','Shared','Authorized independent review'),
)

def route(kind, binary_confirmed=False):
    from .gateway import KINDS
    if kind not in KINDS: raise ValueError('Unknown product type')
    ai=kind in ('AI software','AI-enabled hardware')
    hardware=kind in ('Hardware / IoT','AI-enabled hardware')
    return {c.key: ('not_applicable' if c.key=='hardware' and not hardware else
                    'not_applicable' if c.key in ('binary_classifier','uncertainty') and not ai else
                    'applicability_review_required' if c.key in ('binary_classifier','uncertainty') and not binary_confirmed else
                    'ready' if c.key=='commercial_retrieval' else 'evidence_required') for c in REGISTRY}
