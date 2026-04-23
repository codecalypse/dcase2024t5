import os
from utils import crawl_dataset_metadata, write_metadata_csv


def main():
    train_audio_root = './dcase2024t5_dataset/Development_set/Development_Set/Training_Set'
    train_label_root = './dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Training_Set'
    validation_audio_root = './dcase2024t5_dataset/Development_set/Development_Set/Validation_Set'
    validation_label_root = './dcase2024t5_dataset/Development_set_annotations/Development_Set_annotations/Validation_Set'

    out_path = './dcase2024t5_dataset/metadata_cache.csv'
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    records = []
    records += crawl_dataset_metadata(train_audio_root, train_label_root, split_name='train')
    records += crawl_dataset_metadata(validation_audio_root, validation_label_root, split_name='validation')

    write_metadata_csv(records, out_path)
    print(f'Wrote {len(records)} rows to {out_path}')


if __name__ == '__main__':
    main()
