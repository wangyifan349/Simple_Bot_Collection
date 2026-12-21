# Install from the official GitHub repository:
# python -m pip uninstall -y bip-utils
# python -m pip install --upgrade git+https://github.com/ebellocchia/bip_utils.git
#
# Official repository:
# https://github.com/ebellocchia/bip_utils

from bip_utils import (
    Bip39MnemonicGenerator,
    Bip39WordsNum,
    Bip39SeedGenerator,
    Bip84,
    Bip84Coins,
)


PASSPHRASE = ""

# Generate a 24-word mnemonic
mnemonic = Bip39MnemonicGenerator().FromWordsNumber(
    Bip39WordsNum.WORDS_NUM_24
)

# Generate the seed from the mnemonic
seed_bytes = Bip39SeedGenerator(mnemonic).Generate(PASSPHRASE)
# Create a Bitcoin mainnet BIP84 context
bip84_ctx = Bip84.FromSeed(
    seed_bytes,
    Bip84Coins.BITCOIN,
)
print(f"Mnemonic: {mnemonic}")
print()
print("Index\tAddress")

# Generate 10 hardened addresses
for index in range(10):
    path = f"m/84'/0'/0'/0/{index}'"
    address_ctx = bip84_ctx.DerivePath(path)
    address = address_ctx.PublicKey().ToAddress()
    print(f"{index}\t{address}")
