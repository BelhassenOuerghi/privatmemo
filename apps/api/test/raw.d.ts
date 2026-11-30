/**
 * The test runner can import a file as its text with the `?raw` suffix. The Worker's types know nothing
 * about that, and nothing about Node's file system either, so this is how a test reads the configuration.
 */
declare module '*?raw' {
  const text: string;
  export default text;
}
