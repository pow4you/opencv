declare module '@opencvjs/web/lib/opencv_js.js' {
  export default function createOpenCV(options?: { printErr?(text: string): void }): Promise<unknown>
}
