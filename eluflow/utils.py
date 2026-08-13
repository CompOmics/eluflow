import keras
from rdkit import Chem


def permute_smiles(
    smiles: str,
    num_smiles: int | None = None,
    *,
    isomeric_smiles: bool = True,
    kekule_smiles: bool = False,
    all_bonds_explicit: bool = False,
    all_hydrogens_explicit = False, 
    random_seed: int = None,
) -> str | list[str]:
    '''Generates permuted SMILES.
    
    If `num_smiles` is specified, a list of permuted SMILES is returned. 

    Args:
        smiles:
            A SMILES string.
        num_smiles: 
            Number of permuted SMILES. If None, a single random
            SMILES is generated and returned.
    '''
    if keras.ops.is_tensor(smiles):
        # For tf.py_function input. Only in eager mode.
        smiles = smiles.numpy().decode('utf-8')
        
    random_seed = random_seed or 0
    num_smiles_int = num_smiles or 1 
    mol = Chem.MolFromSmiles(smiles)
    
    if mol is None:
        raise ValueError(f'Could not permute SMILES: {smiles}')
        
    random_smiles = Chem.MolToRandomSmilesVect(
        mol, 
        num_smiles_int, 
        randomSeed=random_seed, 
        isomericSmiles=isomeric_smiles,
        kekuleSmiles=kekule_smiles,
        allBondsExplicit=all_bonds_explicit,
        allHsExplicit=all_hydrogens_explicit,
    )
    if not num_smiles:
        return random_smiles[0]
    return random_smiles

