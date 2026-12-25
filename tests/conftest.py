"""Shared pytest fixtures for poppy-agent tests."""
from __future__ import annotations

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa


@pytest.fixture(scope="session")
def rsa_identity_key() -> rsa.RSAPrivateKey:
    """Reusable RSA-2048 identity key shared across tests to avoid repeated keygen."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)
