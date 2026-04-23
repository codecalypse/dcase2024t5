from training_modules import DcaseTargetDataset


def main():
    audio_root = './dcase2024t5_dataset/Development_set/Development_Set/Training_Set'
    label_root = './dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Training_Set'

    dataset = DcaseTargetDataset(
        audio_root=audio_root,
        label_root=label_root,
        target_species=None,
        n_context_segments=25,
        n_fft=1024,
        hop_length = 256,
        n_mels = 128,
    )

    sample = dataset[0]
    print('audio:', sample['audio_path'])
    print('species:', sample['target_species'])
    print('dt:', sample['dt'])
    print('context segments:', len(sample['context_segments']))
    print('query segments:', len(sample['query_segments']))
    print('query targets shape:', sample['query_targets'].shape)


if __name__ == '__main__':
    main()
