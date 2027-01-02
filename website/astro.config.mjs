import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import minifyDist from './integrations/minify-dist.mjs';

const structuredData = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      '@id': 'https://rustcv.org/#website',
      url: 'https://rustcv.org/',
      name: 'RustCV',
      description:
        'Modern, zero-copy computer vision framework for the Rust era — OpenCV-familiar API with native Linux V4L2, macOS AVFoundation, Windows MSMF, and WebAssembly support.',
      inLanguage: ['en', 'zh-CN'],
      publisher: {
        '@id': 'https://rustcv.org/#organization',
      },
    },
    {
      '@type': 'Organization',
      '@id': 'https://rustcv.org/#organization',
      name: 'RustCV',
      url: 'https://rustcv.org/',
      logo: 'https://rustcv.org/apple-touch-icon.png',
      sameAs: [
        'https://github.com/RustCV/RustCV',
        'https://github.com/RustCV/rustcv-python',
        'https://crates.io/crates/rustcv',
        'https://discord.gg/HkskXFgWAE',
      ],
    },
    {
      '@type': 'SoftwareSourceCode',
      '@id': 'https://rustcv.org/#software',
      name: 'RustCV',
      alternateName: ['rustcv', 'rustcv-camera', 'rustcv-doctor', 'rustcv-simulation'],
      version: '0.6.0',
      description:
        'Pure-Rust, zero-copy, cross-platform computer vision library with zero-allocation imgproc operators and native camera capture.',
      codeRepository: 'https://github.com/RustCV/RustCV',
      programmingLanguage: 'Rust',
      license: [
        'https://opensource.org/licenses/MIT',
        'https://www.apache.org/licenses/LICENSE-2.0',
      ],
      operatingSystem: ['Linux', 'macOS', 'Windows', 'Android', 'WebAssembly'],
      applicationCategory: 'DeveloperApplication',
      url: 'https://rustcv.org/',
      keywords:
        'RustCV, Rust computer vision, OpenCV Rust, zero-copy camera capture, V4L2, AVFoundation, Media Foundation, WebAssembly computer vision, embodied AI, robotics vision',
    },
  ],
};

export default defineConfig({
  site: 'https://rustcv.org',
  integrations: [
    starlight({
      title: 'RustCV',
      description:
        'Modern, zero-copy computer vision framework for the Rust era — OpenCV-compatible API with native Linux V4L2, macOS AVFoundation, Windows MSMF, and WebAssembly support.',
      logo: {
        dark: './src/assets/logo-dark.svg',
        light: './src/assets/logo-light.svg',
        alt: 'RustCV Logo',
      },
      favicon: '/favicon.svg',
      defaultLocale: 'root',
      locales: {
        root: {
          label: 'English',
          lang: 'en',
        },
        zh: {
          label: '简体中文',
          lang: 'zh-CN',
        },
      },
      social: {
        github: 'https://github.com/RustCV/RustCV',
        discord: 'https://discord.gg/HkskXFgWAE',
      },
      editLink: {
        baseUrl: 'https://github.com/RustCV/RustCV/edit/main/website/',
      },
      components: {
        SiteTitle: './src/components/SiteTitle.astro',
        Hero: './src/components/Hero.astro',
        PageFrame: './src/components/PageFrame.astro',
        Footer: './src/components/Footer.astro',
      },
      head: [
        {
          tag: 'meta',
          attrs: {
            name: 'keywords',
            content:
              'RustCV, Rust computer vision, OpenCV Rust, rustcv-camera, zero-copy camera, V4L2, AVFoundation, Media Foundation, WebAssembly CV, wasm32, embodied AI, robotics vision',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'author',
            content: 'RustCV Contributors',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'robots',
            content:
              'index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'theme-color',
            content: '#090D16',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'apple-touch-icon',
            sizes: '180x180',
            href: '/apple-touch-icon.png',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'alternate',
            type: 'text/plain',
            href: 'https://rustcv.org/llms.txt',
            title: 'LLMs.txt — AI-friendly documentation index',
          },
        },
        {
          tag: 'link',
          attrs: {
            rel: 'alternate',
            type: 'text/plain',
            href: 'https://rustcv.org/llms-full.txt',
            title: 'LLMs Full — Complete single-file RustCV reference',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:site_name',
            content: 'RustCV',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image',
            content: 'https://rustcv.org/og-image.png',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image:width',
            content: '1200',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image:height',
            content: '630',
          },
        },
        {
          tag: 'meta',
          attrs: {
            property: 'og:image:alt',
            content: 'RustCV — Modern, zero-copy computer vision framework for Rust',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:card',
            content: 'summary_large_image',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:image',
            content: 'https://rustcv.org/og-image.png',
          },
        },
        {
          tag: 'script',
          attrs: {
            type: 'application/ld+json',
          },
          content: JSON.stringify(structuredData),
        },
        {
          tag: 'script',
          content:
            'var _hmt=_hmt||[];(function(){var hm=document.createElement("script");hm.src="https://hm.baidu.com/hm.js?1dd924ab91467ba17a8f7bf532ceadf3";var s=document.getElementsByTagName("script")[0];s.parentNode.insertBefore(hm,s);})();',
        },
      ],
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          translations: { 'zh-CN': '快速开始' },
          items: [
            { slug: 'guides/introduction' },
            { slug: 'guides/installation' },
            { slug: 'guides/quick-start' },
          ],
        },
        {
          label: 'Core Guides',
          translations: { 'zh-CN': '核心指南' },
          items: [
            { slug: 'guides/videocapture' },
            { slug: 'guides/zero-copy-camera' },
            { slug: 'guides/pixel-formats' },
            { slug: 'guides/mat-drawing-highgui' },
            { slug: 'guides/opencv-migration' },
          ],
        },
        {
          label: 'Architecture & Platforms',
          translations: { 'zh-CN': '架构与平台' },
          items: [
            { slug: 'architecture/overview' },
            { slug: 'platforms/linux-v4l2' },
            { slug: 'platforms/macos-avf' },
            { slug: 'platforms/windows-msmf' },
            { slug: 'platforms/web-wasm' },
          ],
        },
        {
          label: 'Testing & Reference',
          translations: { 'zh-CN': '测试与参考' },
          items: [
            { slug: 'testing/simulation' },
            { slug: 'testing/hardware-qa' },
            { slug: 'reference/roadmap' },
            { slug: 'reference/changelog' },
            { slug: 'reference/contributing' },
          ],
        },
      ],
    }),
    sitemap(),
    minifyDist(),
  ],
});
