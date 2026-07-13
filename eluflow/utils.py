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
    random_seed = random_seed or 0
    num_smiles = num_smiles or 1 
    mol = Chem.MolFromSmiles(smiles)
    random_smiles = Chem.MolToRandomSmilesVect(
        mol, 
        num_smiles, 
        randomSeed=random_seed, 
        isomericSmiles=isomeric_smiles,
        kekuleSmiles=kekule_smiles,
        allBondsExplicit=all_bonds_explicit,
        allHsExplicit=all_hydrogens_explicit,
    )
    if not num_smiles:
        return random_smiles[0]
    return random_smiles

