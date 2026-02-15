#!/usr/bin/env node

import { main } from '../src/index.js';

main().catch((error) => {
  console.error('错误:', error.message);
  process.exit(1);
});
