export function fileProblem(file) {
  if (!/\.(pdf|jpe?g|png)$/i.test(file.name)) return '请选择 PDF、JPG 或 PNG 文件。';
  if (!file.size) return '文件为空，请重新选择。';
  if (file.size > 20 * 1024 ** 2) return '文件超过 20 MB，请压缩后重新选择。';
  return '';
}

export function allowFileDrop(input, receive) {
  const area = input.closest('.upload');
  area.addEventListener('dragover', event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = input.matches(':disabled') ? 'none' : 'copy';
    area.classList.toggle('dragging', !input.matches(':disabled'));
  });
  area.addEventListener('dragleave', event => {
    if (!area.contains(event.relatedTarget)) area.classList.remove('dragging');
  });
  area.addEventListener('drop', event => {
    event.preventDefault();
    area.classList.remove('dragging');
    if (!input.matches(':disabled') && event.dataTransfer.files.length) receive([...event.dataTransfer.files]);
  });
}
