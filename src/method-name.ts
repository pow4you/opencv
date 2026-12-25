/** `cv.Canny` is `image.canny` in a chain: Python's names on `cv`, and JavaScript's style for methods. */
export const methodName = (fn: string): string => fn.replace(/^[A-Z]+$|^[A-Z]/, (capitals) => capitals.toLowerCase())
